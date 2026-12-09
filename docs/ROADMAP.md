# Extensa Roadmap — Phases 8–11

**Goal:** Push cold 8K prefill below `1.8s` (`> 4,700 tok/s`, target `~1.4–1.65s`), tighten interactive decode throughput & VRAM efficiency, make speculative drafting self-tuning, and enforce disciplined, drift-proof benchmarking across an 8 GB consumer laptop GPU — while keeping **raw Hugging Face safetensors**, **`Q6_32` dense decode fidelity (`KLD <= 0.025`)**, **zero Python at runtime**, and **full cross-arch (`sm_61`–`sm_120a`) + Windows MSVC compatibility**.

---

## Verified Baseline (`b289469` / `dc7ead1`, 115W RTX 5060 Laptop 8 GB)

Measured on `prompt_8k.txt` (`B=8406`, `--kv-mode int4 --ctx 131072 --effort off --temp 0.0 --profile`):

- **Cold 8.4K prefill:** **`2.52s` (`3,336 tok/s`)** (+83% vs `d364bcb` `4.61s / 1,822 tok/s`)
- **Interactive chat (`T=0.7`, `--ctx 131072 --kv-mode int4`):** **`133–166 tok/s`** (`100–120 tok/s` @ 8K, `149–213 tok/s` code/JSON)
- **True Prefill KLD vs `BF16 + INT8_KV` gold reference (`n=129`):** **`0.0184`** dense (`1024+128`, `100%` top-5), **`0.0155`** sparse (`3072+128`, `97.7%` top-1)
- **Unit & kernel parity suite:** `99/99` PASS, Windows CI green (`dynamic-md`, `static-mt`, `pascal-sm61`)

### Cold 8.4K Prefill Stage Breakdown (`2,520 ms`)

| Stage | Baseline (`b289469`) | Share | Target Floor | Projected Saving |
|---|---:|---:|---:|---:|
| **`qsa`** (12 layers) | `698.1 ms` | 27.7% | `260–320 ms` | **`-380 to -440 ms`** |
| **`moe`** (60 layers, `9.81 GB` PCIe) | `642.2 ms` | 25.5% | `360–420 ms` | **`-220 to -280 ms`** |
| **`gdn`** (48 layers) | `540.1 ms` | 21.4% | `260–300 ms` | **`-240 to -280 ms`** |
| **`hc`** (60 layers) | `293.1 ms` | 11.6% | `250–280 ms` | `-15 to -40 ms` |
| **`ple`** (deduped NVMe + staging) | `241.5 ms` | 9.6% | `90–120 ms` | **`-120 to -150 ms`** |
| **`restore` + `setup`** | `105.0 ms` | 4.2% | `70–90 ms` | `-15 to -30 ms` |
| **Total** | **`2,520 ms`** | 100% | **`~1,400–1,650 ms`** | **`~870–1,120 ms` (`> 5,000 tok/s`)** |

---

## Predict → Confirm → Kill Track Budgets

Every track below follows **Predict → Confirm → Kill**: declare the predicted gain and kill line up front, judge via interleaved `A, B, B, A` paired runs (`tools/bench_ab.py`) against the measured A/A noise floor, and immediately revert + document in [DEAD_ENDS.md](DEAD_ENDS.md) if killed.

### Phase 8 — Sub-1.8s Cold 8K Prefill (`2,520 ms → < 1,800 ms`)

| Track | Scope & Key Levers | Predicted Gain | Confirm Gate | Kill Line |
|---|---|---|---|---|
| **8A: QSA TC Indexer & Fused Prefill** | Batched Tensor Core QSA indexer (queries in registers sharing pooled key blocks across 16 queries × 4 heads), fast block-level radix top-k, fused norm + Q-sigmoid output gate inside 2Q/CTA sparse/dense QSA prefill, 4Q/CTA dense + software-pipelined sparse K/V loads (`ops_qsa.cu`, `engine_prefill.cpp`). | `-350 to -440 ms` (`698 → 260–320 ms`) | Interleaved `A/B/B/A` on 8.4K `--profile`; dense & sparse KLD `<= 0.025`; zero extra `n_borrow`. | `< 100 ms` net prefill gain, or KLD `> 0.025`. |
| **8B: GDN 2-Pass TC WY Prefill** | 2-pass prep + scan Chunk-64 WY prefill using `mma.sync` Tensor Cores (split-FP16/BF16 with FP32 accumulate; GeForce 2×-rate `f16` cross-terms), register-resident FP32 `S[128][128]` scan with input prefetch & reduced SMEM (`ops_gdn.cu`). *Avoid monolithic single-pass WY.* | `-240+ ms` (`540 → 260–300 ms`) | Interleaved `A/B/B/A` vs `EXTENSA_GDN_WY_LEGACY=1`; `< 1e-4` parity vs FP32 ref. | `< 80 ms` net prefill gain, or parity drift `> 1e-4`. |
| **8C: MoE Zipf Split, Batched PCIe DMA & PLE Overlap** | `gridDim.z` M-block split for Zipf hot experts (`gemv_moe_nvfp4.cu`), `cudaMemcpyBatchAsync` (guarded `CUDART_VERSION >= 13000` with CUDA 12.8 fallback), cross-layer PCIe expert prefetch during dense compute, stabilized partial 2 MiB THP pin ceiling, double-buffered PLE H2D overlap (`engine_prefill.cpp`). *Do NOT overlap memory-bound glue with heavy dense GEMMs.* | `-280 to -370 ms` (`moe 642 → ~400 ms`, `ple 242 → ~110 ms`) | Interleaved `A/B/B/A` with pinned-GiB stability check; zero decode regression. | `< 60 ms` combined `moe+ple` gain, or decode regression `> 1.5%`. |

### Phase 9 — Decode Kernel Floor & Memory Bandwidth Wins

| Track | Scope & Key Levers | Predicted Gain | Confirm Gate | Kill Line |
|---|---|---|---|---|
| **9A: Bit-Exact Screened `lm_head`** | Zero-extra-VRAM bit-plane `Q6_32` layout (`hi4` + scales screen pass reading ~55% of bytes, provable interval `[c - m, c + m]`, exact `Q6_32` dot only on survivors) for argmax & top-k (`k <= 64`) (`gemv_q6.cu`, `engine_decode.cpp`). Toggle: `EXTENSA_SCREENED_LMHEAD=1/0`. | `-0.4 to -0.5 ms/round` (`1.14 → ~0.65 ms/r`) | **100% bit-exact** argmax & top-k (`k=40`) parity vs full `Q6_32` across `B=1..9` + `A/B/B/A` decode gain. | Any bit mismatch vs full `Q6_32`, or `< 0.15 ms/round` gain. |
| **9B: FP16 Transposed GDN State** | Store persistent GDN recurrent state `S[hv][dv][dk]` in FP16 (`half`, 10-bit mantissa) with coalesced 64 B/warp layout while running all recurrence/ReplaySSM/prefill math in FP32 (`EXTENSA_GDN_STATE_FP32=1` fallback). Bump disk prefix-cache format version cleanly. | `-30 MB` state/session, 2× prefix-cache capacity, halved GDN state bandwidth | ReplaySSM (`V=1..16`) + RAM/NVMe prefix-cache roundtrip tests; KLD `<= 0.025`. | KLD `> 0.025`, or ReplaySSM parity failure. |
| **9C: Off-Path LRFU Swaps & Reuse-Gated Admission** | Plan LRFU decay/victims on host while GPU runs DFlash2 draft; launch `copy_stream_` swaps with event-guarded commit (`LAG=1/2` / `NOWAIT`); hysteresis reuse-gated eviction (`engine_cache.cpp`, `engine_decode.cpp`). *No predictive prefetch during DDR5-saturated CPU decode.* | `+2–5%` decode tok/s & higher decode hit rate | `A/B/B/A` on `chat_t07` & `ctx8k_greedy`; verify decode hit rate does not drop. | `< 1%` decode gain, or hit-rate regression. |
| **9D: HC Alias Deduplication** | Deduplicate aliased `pmix == premix` / redundant post-pre reductions across consecutive HC sites (`ops_hc_ple.cu`). | `-10 to -25 ms` prefill / minor decode savings | Tight parity test + `A/B/B/A` check. | Parity drift, or below A/A noise floor. |

### Phase 10 — Adaptive Speculative Decoding

| Track | Scope & Key Levers | Predicted Gain | Confirm Gate | Kill Line |
|---|---|---|---|---|
| **10A: Online Speculative Draft-Width Cost Model** | Track live EMA per-slot conditional accept probabilities `sigma[j]` and measured `D(g)` / `V(v+1)` step costs; pick `v* = argmax_v E[a(v)+1] / (D + V(v+1))` snapped to verify tile stairs (`dflash2.cpp`, `engine_decode.cpp`, `EXTENSA_SPEC_COST_MODEL=1/0`). | `+3–8%` interactive `T=0.7` & mixed-entropy decode | `A/B/B/A` across 5-workload harness (`chat_t07`, `code_greedy`, `json_greedy`, `ctx8k_greedy`, `ctx8k_t07`). | Neutral or negative geomean across the 5 workloads. |
| **10B: DFlash2 Rejected-Row Re-Anchoring** | Reuse already-projected target hidden states / drafter K/V from rejected verify rows to seed higher-acceptance Branch B continuation (`EXTENSA_DFLASH_REANCHOR=1/0`, zero greedy output change, zero extra target verify cost). | `+2–6%` interactive decode if Branch B win rate rises | Exact greedy parity + `A/B/B/A` on `chat_t07` and `code_greedy`. | `< 2%` interactive tok/s gain (keep disabled by default or revert). |

### Phase 11 — Harness Discipline, Zero-Flag Auto-Config & Docs

- **Benchmark judge (`tools/bench_ab.py`):** Zero-dependency Python 3 dev tool running interleaved `A, B, B, A` paired runs (and `--aa` noise-floor checks) with `nvidia-smi` thermal/idle gating, per-stage timing & pinned-RAM parsing, and non-zero kill-line exits.
- **Zero-flag hardware auto-config (`include/extensa/core/auto_config.hpp`, `src/main.cpp`):**
  - When `--kv-mode` is omitted (or `auto`) in `qwen4_moe` `serve`/`generate`, auto-selects `int4` on `<= 10 GiB` VRAM GPUs whenever `--ctx >= 32768` (keeping `int8` at default `16384` and on `> 10 GiB` GPUs).
  - When `--prefix-cache-disk-mib` (and `EXTENSA_PREFIX_CACHE_DISK_MIB`) is unset in `qwen4_moe` `serve`, auto-enables `2048 MiB` when the cache filesystem has `>= 16 GiB` free space (pass `--prefix-cache-disk-mib 0` to disable).
- **Engineering docs:** `docs/ROADMAP.md`, `docs/DEAD_ENDS.md`, and `AGENTS.md` optimization discipline.

---

## Mandatory Merge Gates (All Tracks)

1. `./build/extensa-test`: **100% PASS** (`qwen4_moe,inkling2_mini` built cleanly with **0 warnings**).
2. Portability check: clean compile on `sm_120a` and `sm_75`, plus `--target-os=windows --cuda-arch=61` configure check and green Windows CI (`dynamic-md`, `static-mt`, `pascal-sm61`).
3. Accuracy check: True Prefill & Decode KLD `<= 0.025` vs token-by-token `BF16 + INT8_KV` gold reference (and **100% bit-exact** argmax/top-k for Phase 9A).
4. Performance check: Interleaved `A/B/B/A` via `tools/bench_ab.py` clears the track's kill line and measured A/A noise floor with no unexpected pinned-RAM drift or decode regression.
