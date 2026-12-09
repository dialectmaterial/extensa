# Phase 8 Note: Sub-1.8s Cold 8K Prefill (`> 4,700 tok/s`)

**Goal:** Beat Basalt `v0.7.1`'s hottest warm-RAM 8K prefill ceiling (`1.84s` / `4,589 tok/s` on `ctx8k_t07` run 2) outright while keeping **raw Hugging Face safetensors** (zero conversion), **`Q6_32` dense decode fidelity** (`KLD <= 0.025`), and **zero decode regression**.

## Current Baseline (`main` @ `b289469`, 115W RTX 5060 Laptop 8 GB)

Measured on `prompt_8k.txt` (`B=8406`, `--kv-mode int4 --ctx 131072 --effort off --temp 0.0`):
- **Total cold prefill:** **`2.52s` (`3,335.5 tok/s`)** (+83.0% vs `d364bcb` `4.61s / 1,822 tok/s`)
- **Harness `ctx8k_greedy`:** `2.55s / 2.37s` (`3,032 / 3,277 tok/s`) — already beats Basalt `v0.7.1` (`4.26s / 2.67s`) on **both** runs
- **Harness `ctx8k_t07`:** `2.29s / 2.35s` (`3,388 / 3,295 tok/s`) — beats Basalt cold run 1 (`2.60s`), trails Basalt hot run 2 (`1.84s`) by **`~450–500 ms`** (`~700 ms` on 8,406 tokens)
- **True Prefill KLD vs `BF16 + INT8_KV` gold reference (`n=129`):** Dense `1024+128` mean **`0.01836`** (`in_top5=100.0%`), Sparse `3072+128` mean **`0.01546`** (`top1=97.7%`)

### Stage Breakdown of `2,520 ms` (8,406 tokens)

| Stage | Current (`b289469`) | Share | Target Floor | Projected Saving |
|---|---:|---:|---:|---:|
| **`qsa`** (12 layers) | `698.1 ms` | 27.7% | `~250–300 ms` | **`-400 ms`** |
| **`moe`** (60 layers, 9.81 GB PCIe) | `642.2 ms` | 25.5% | `~320–360 ms` | **`-280 ms`** |
| **`gdn`** (48 layers) | `540.1 ms` | 21.4% | `~260–300 ms` | **`-260 ms`** |
| **`hc`** (60 layers) | `293.1 ms` | 11.6% | `~240–260 ms` | `-40 ms` |
| **`ple`** (deduped NVMe + staging) | `241.5 ms` | 9.6% | `~80–100 ms` | **`-150 ms`** |
| **`restore` + `setup`** | `105.0 ms` | 4.2% | `~70–90 ms` | `-20 ms` |
| **Total** | **`2,520 ms`** | 100% | **`~1,400–1,600 ms`** | **`~1,000+ ms` (`> 5,200 tok/s`)** |

---

## Four Attack Vectors

### 1. QSA Indexer & Sparse Attention (`698 ms -> ~260 ms`, `-400 ms`)
- **Files:** `src/models/qwen4_moe/ops_qsa.cu`, `src/models/qwen4_moe/engine_prefill.cpp`
- **Why it's still slow:** Only 12 QSA layers take 28% of total prefill (`58 ms/layer`). Dense Q/K/V/O FP8-TC projections are only ~60 ms total; the remaining ~630 ms is `8K × 8K` indexer scoring + top-k compaction + sparse attention.
- **Work items:**
  1. Profile exact sub-timers inside `qsa` (`proj` vs `indexer_score` vs `radix_topk` vs `sparse_attn` vs `kv_pack`).
  2. Replace per-token indexer scoring with a **Blackwell FP8 Tensor Core `64×64` tiled `Q_idx @ K_idx^T`** kernel (or chunked `cublasLt` FP8 GEMM into L2-resident score tiles) with fused **4-token block max/mean pooling** before top-k.
  3. Investigate `4Q/CTA` or FlashAttention-style warp-specialized `qsa_prefill_sparse_i4_tc` if sparse attention itself remains >150 ms after indexer optimization.

### 2. GDN Chunkwise Tensor Core Scan (`540 ms -> ~270 ms`, `-260 ms`)
- **Files:** `src/models/qwen4_moe/ops_gdn.cu`, `src/models/qwen4_moe/engine_prefill.cpp`
- **Why it's still slow:** 48 GDN layers spend `11.2 ms/layer` across `C=64` chunkwise Schur-complement WY prep (`K @ K^T`, triangular solve, `W`/`U` build) and chunk scan (`Q @ K^T`, `Q @ S`, `S += K^T @ V_new`).
- **Work items:**
  1. Profile sub-timers inside `gdn` (`proj` vs `conv1d` vs `wy_prep` vs `chunk_scan` vs `out_norm_gate`).
  2. Move the `C=64` intra-chunk `K @ K^T` / `Q @ K^T` and inter-chunk `Q @ S` / `K^T @ V` matmuls onto `mma.sync` FP16/BF16 Tensor Cores (keeping recurrent state `S` in FP32 for exact ReplaySSM parity).
  3. Fuse remaining elementwise prep/decay steps to minimize GDDR7 round-trips.

### 3. Cross-Layer PCIe DMA Overlap for MoE (`642 ms -> ~340 ms`, `-280 ms`)
- **Files:** `src/models/qwen4_moe/engine_prefill.cpp`, `src/ops/gemv_moe_nvfp4.cu`
- **Why it's still slow:** `9.81 GB` of NVFP4 experts over PCIe takes `~410 ms` serialized inside the `moe` phase, while the GPU's async PCIe copy engine sits **completely idle** during the `~1,500 ms` of `hc + gdn/qsa` dense compute!
- **Work items:**
  1. Keep a persistent **cross-layer async H2D prefetch queue** on `copy_stream_` that streams uncached experts for layer `L+1` (or speculative hot-miss candidates / next-chunk experts) *while* layer `L` runs `hc` + `gdn`/`qsa` dense compute.
  2. Fix partial-THP pinning variance so unpinned tail layers don't drop back to slow pageable staging (13.8 GiB vs 15.0+ GiB pinned arena).
  3. Ensure `d_stage` ring buffers never stall `compute_stream_` when compute (`55.4 TFLOPS`, `~280 ms` pure compute) outruns PCIe.

### 4. Overlapped PLE Staging (`242 ms -> ~90 ms`, `-150 ms`)
- **Files:** `src/models/qwen4_moe/engine_prefill.cpp`, `src/models/qwen4_moe/ops_hc_ple.cu`
- **Why it's still slow:** Phase 7A overlapped the background `io_uring` read, but PLE host-to-device staging + per-layer unpack/projection still adds `~190–242 ms`.
- **Work items:**
  1. Double-buffer PLE H2D transfer on `copy_stream_` overlapped with the previous layer's `moe` / `hc`.
  2. Verify whether remaining `ple` time is cold NVMe latency vs H2D staging vs `ple_proj` GEMM + residual add.

---

## Verification Gates (Before Merging Any Phase 8 Track)
- `./build/extensa-test`: **100% PASS** (`qwen4_moe` + `inkling2_mini`, 0 warnings)
- **True Prefill KLD** vs token-by-token `BF16 + INT8_KV` gold reference: **`<= 0.025`** on both dense (`1024+128`) and sparse (`3072+128`)
- **Zero decode regression** on 5-workload `bench_harness.py` (`chat_t07`, `code_greedy`, `json_greedy`, `ctx8k_greedy`, `ctx8k_t07`)
- **Windows CI** green across `dynamic-md`, `static-mt`, and `pascal-sm61` (CUDA 12.8)
