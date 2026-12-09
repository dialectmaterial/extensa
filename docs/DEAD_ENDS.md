# Extensa Dead Ends & Verified Traps

A permanent graveyard of optimization ideas that look appealing on paper (or work on datacenter GPUs) but are **empirically verified regressions or non-wins** on Extensa's consumer GPU + hybrid DDR5 architecture (especially 115W RTX 5060 Laptop 8 GB).

**Rule:** Read this file before proposing or coding any kernel, stream-overlap, or scheduling change. Whenever a future lever fails its `A/B/B/A` kill line, append an entry here with the exact numbers and root cause so no session repeats the dead end.

---

## 1. Overlapping Memory-Bound Glue Kernels with Heavy Prefill GEMMs (Power-Capped 115W GPU)

- **Idea:** Launch small memory-bound glue kernels (norms, quantization, residual/HC ops, layout packs) on a secondary CUDA stream concurrently with large FP8/FP4 Tensor Core prefill GEMMs to hide tail latency.
- **Observed Result:** **-8% to -15% drop in GEMM SM clocks** on power-capped 115W RTX 5060 Laptop GPUs, erasing or inverting the expected overlap win.
- **Root Cause:** Under a strict 115W board power limit, large Tensor Core GEMMs already saturate the power envelope. Running concurrent GDDR7-heavy glue kernels draws memory-subsystem and SM power out of the same 115W cap, forcing the GPU boost governor to downclock every SM running the GEMM.
- **Rule:** Serialize memory-bound glue kernels cleanly around heavy prefill GEMMs (or fuse them into producer/consumer kernels). Only overlap **idle-DDR5 PCIe H2D DMA (`copy_stream_`)** with dense GPU compute — PCIe copy engines consume negligible power compared to GDDR7-saturated SM glue waves.

## 2. Predictive Next-Layer Expert Prefetch During DDR5-Saturated CPU Decode

- **Idea:** Predict or speculatively H2D-prefetch layer `L+1` MoE experts over PCIe during layer `L` decode so fewer experts miss on layer `L+1`.
- **Observed Result:** **-25% to -45% decode throughput regression** (`dsx` / hybrid CPU-miss decode regime).
- **Root Cause:** During hybrid decode, AVX-VNNI / AVX2 CPU worker threads computing uncached MoE experts already saturate the host DDR5 memory controllers. Issuing concurrent PCIe H2D reads from the same host RAM arena steals DDR5 bandwidth directly from the CPU miss threads on the critical path, stretching every layer's CPU join bubble far more than the speculative prefetch saves.
- **Rule:** Never run predictive/speculative H2D expert prefetch concurrently with active CPU MoE miss threads. Perform cache promotion copies only when DDR5 is idle (e.g. during GPU-only dense prefill compute, round boundaries, or event-guarded off-path swaps with bounded bandwidth).

## 3. Monolithic Single-Pass GDN Chunkwise WY Kernel on Consumer GeForce

- **Idea:** Fuse all GDN Chunk-64 WY preparation (`K @ K^T`, triangular solve, `W`/`U` formation) and the recurrent chunk scan (`Q @ S`, `W @ S`, `S += K^T @ V_new`, `Q @ K^T`) into one single-pass CUDA kernel to eliminate intermediate GDDR7 traffic.
- **Observed Result:** **0.73×–0.87× regression** on consumer GeForce GPUs (RTX 3060 / RTX 5070, Strata).
- **Root Cause:** Combining WY prep and recurrent scan in one kernel explodes register and shared-memory footprints simultaneously, collapsing SM occupancy and losing parallelism across chunks (Pass 1 is embarrassingly parallel across all `(chunk, v_head)` blocks, whereas Pass 2 is sequential across chunks per `v_head`).
- **Rule:** Always use the **2-pass prep + scan** architecture for GDN WY prefill: Pass 1 parallelizes across `(chunk, v_head)` to produce compact `W`/`U` tiles; Pass 2 streams chunks per `v_head` with `S[128][128]` kept register-resident in FP32 MMA accumulators.

## 4. Hand-Written SASS for FP8 Pack, `tanh`, and Simple Elementwise Ops

- **Idea:** Replace CUDA C++ / PTX intrinsics for FP8 E4M3 packing, `tanhf`, and standard elementwise math with hand-tuned SASS / binary patching.
- **Observed Result:** **0% meaningful gain**, high fragility across CUDA releases and architectures (`sm_61`, `sm_75`, `sm_86`, `sm_89`, `sm_120a`).
- **Root Cause:** Modern `nvcc` (CUDA 12.x/13.x) already emits optimal `cvt` / `MUFU.TANH` SASS sequences for standard intrinsics (`__nv_cvt_float_to_fp8`, `__tanhf`, fast-math PTX).
- **Rule:** Do not hand-write SASS for packing or transcendentals. Reserve inline PTX strictly for hardware instructions `nvcc` does not expose cleanly (e.g. Blackwell `sm_120a` `cvt.rn.f16x2.e2m1x2`, explicit `mma.sync` shapes, `cp.async`, or PDL grid-dependency controls).

## 5. Offline `cublasLt` Exhaustive Algorithm Search at Large-M Prefill

- **Idea:** Run an offline or startup autotuner sweeping all `cublasLtMatmulAlgoGetHeuristic` / exhaustive algorithms for large-M (`M >= 1024`) FP8/BF16 prefill GEMMs and cache the winning algorithm IDs on disk.
- **Observed Result:** Within **~1%** of default `cublasLt` heuristic selection at large-M prefill shapes.
- **Root Cause:** Large-M, power-capped dense prefill GEMMs on Blackwell are well-covered by NVIDIA's built-in `cublasLt` heuristics once an adequate workspace (e.g. `>= 32 MiB`) is provided; exhaustive search adds startup overhead, GPU-SKU cache invalidation complexity, and negligible real wall-clock gain.
- **Rule:** Use `cublasLt` heuristic selection with proper workspace sizing for large-M prefill GEMMs. Spend engineering time on higher-leverage structural wins (QSA indexer/sparse attention, GDN TC scan, MoE PCIe/Zipf overlap).

---

## Logging Future Dead Ends

When a candidate optimization fails its kill line under `tools/bench_ab.py`, append a numbered section above with:
1. **Idea** (what was tried + commit/branch)
2. **Observed Result** (paired `B - A` median, min/max, and A/A noise floor)
3. **Root Cause** (hardware/memory/occupancy reason)
4. **Rule** (actionable guardrail for future sessions)
