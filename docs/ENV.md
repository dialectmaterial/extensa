# Environment variables

Every `EXTENSA_*` environment variable the runtime reads, grouped by area. Run `python3 -B scripts/check_env_docs.py --list` for the live list of keys and the files that read them. CI fails when a key is read in `src/` or `include/` but missing here, or listed here but no longer read.

**Stability:** every key on this page is an unstable tuning or diagnostic knob, not part of the `v1.0.0` public surface (see [STABILITY.md](STABILITY.md)). Keys may change, change default, or disappear in any release. A CLI flag, where one exists, is the supported way to set the same thing.

Conventions:

- **Boolean** keys use `atoi`: `0` turns the feature off, any other integer turns it on. Unset or empty keeps the default. Some keys only check for exactly `0` (marked "`=0` disables").
- Numeric keys outside the stated range are ignored unless the entry says the value is clamped.
- "Blackwell" means compute capability 12.x (`sm_120a`); "Ada" means `sm_89`.
- Unless the entry names another model, a key applies to `qwen4_moe`.

## Memory and VRAM

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_VRAM_RECLAIM` | on | Boolean. VRAM reclaim policy with FP8 dense weights: INT8 DFlash2 drafter KV ring, NVFP4 `hc.up` by default, and the matching memory plan. Required by `EXTENSA_VRAM_RECLAIM_WEIGHTS`. | `include/extensa/models/qwen4_moe/config.hpp` |
| `EXTENSA_VRAM_RECLAIM_WEIGHTS` | off | Boolean. Compresses dense weights (router gate BF16 to Q6_32, `hc.up` FP8 to Q6_256). Off by default because it changes routing numerics. | `include/extensa/models/qwen4_moe/config.hpp` |
| `EXTENSA_SC6_SCALES` | on | Boolean. Lossless 6-bit packed UE4M3 scales for routed NVFP4 experts (saves 48 KiB per expert). Not used with `--expert-store mmap`. | `include/extensa/models/qwen4_moe/config.hpp` |
| `EXTENSA_SHARED_NVFP4` | on for `sm_80`+ | Boolean. Packs the shared expert as NVFP4. Ignored on `sm_61` and with `EXTENSA_DENSE_BF16`. | `src/models/qwen4_moe/config.cpp` |
| `EXTENSA_HC_NVFP4` | off | Boolean. Packs hyper-connection weights as NVFP4. | `src/models/qwen4_moe/config.cpp` |
| `EXTENSA_HC_UP_NVFP4` | on when shared NVFP4 and VRAM reclaim are on | Boolean. Packs `hc.up` as NVFP4. | `src/models/qwen4_moe/config.cpp` |
| `EXTENSA_DENSE_BF16` | off | Boolean. Keeps dense weights in BF16 instead of on-load FP8 packing; this is the BF16 gold path for KLD. Also part of the prefix-cache model fingerprint (`main.cpp` checks for a leading `1`). | `src/models/qwen4_moe/weights.cpp`, `src/main.cpp` |
| `EXTENSA_VRAM_HEADROOM_MIB` | `--vram-headroom` (64) | VRAM left free when sizing the expert cache, 16–1024 MiB. Overrides the CLI value. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_VRAM_KV_PAGES` | auto | Caps the number of QSA KV pages kept in VRAM (`>= 0`, capped at the context's page count). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_KV_HOST_CAP_PAGES` | auto (spill when host `MemAvailable` drops below 4 GiB) | Caps KV pages held in host RAM before NVMe spill (`>= 0`). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_MAX_VRAM_SLOTS` | auto | Caps the number of VRAM expert-cache slots (`>= 0`). | `src/models/qwen4_moe/weights.cpp` |
| `EXTENSA_PIN_HEADROOM_MIB` | about 2.5 GiB | Host RAM left unpinned when pinning the expert arena, 256–16384 MiB. | `src/core/memory.cu` |
| `EXTENSA_PIN_SLAB_MIB` | 512 | Size of each pinned slab, 2–4096 MiB. | `src/core/memory.cu` |
| `EXTENSA_PIN_MAX_MIB` | unlimited | Upper bound on pinned host memory (`>= 0` MiB). | `src/core/memory.cu` |
| `EXTENSA_PIN_CEILING_MIB` | unlimited | Second upper bound on pinned host memory; the lower of this and `EXTENSA_PIN_MAX_MIB` wins. | `src/core/memory.cu` |
| `EXTENSA_DISABLE_THP_PIN` | off | Boolean. Skips the 2 MiB-aligned transparent-hugepage pinned arena and its host registration. | `src/core/memory.cu` |
| `EXTENSA_CPU_THP` | on | Boolean. Advises transparent hugepages on the CPU MoE expert arena. | `src/core/memory.cu` |
| `EXTENSA_PLE_CACHE_MB` | `--ple-cache-mb`, else 64 on hosts with 24 GiB RAM or more, otherwise 8 | Size of the in-RAM PLE row cache in MiB (1–256). Only read when `--ple-cache-mb` is not given. | `src/models/qwen4_moe/engine_init.cpp` |

## Prefill and decode

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_MAX_PREFILL_BATCH` | 16384 | Largest prefill megabatch in tokens (values from 256 up to 16384). | `src/models/qwen4_moe/engine_prefill_cache.cpp` |
| `EXTENSA_PREFILL_CPU_SHARE` | auto-tuned | Fraction of prefill MoE work sent to the CPU, clamped to 0.0–1.0. | `src/models/qwen4_moe/engine_internal.hpp` |
| `EXTENSA_PREFILL_FP8_TC` | on for `sm_89`+ | `=0` disables FP8 tensor-core prefill GEMMs. Cannot enable them below `sm_89`. | `src/ops/gemm.cu` |
| `EXTENSA_PREFILL_FP8_FAST_ACCUM` | on | Boolean. Uses cuBLASLt FP8 fast accumulation in prefill. | `src/ops/gemm.cu` |
| `EXTENSA_PREFILL_FP4_TC` | on for `sm_100`+ | `=0` disables FP4 tensor-core grouped MoE prefill kernels. Needs a CUDA toolkit with FP4 support. | `src/ops/gemv_moe_nvfp4_prefill.cu` |
| `EXTENSA_PREFILL_MOE_OPT` | on for Blackwell | Boolean. Blackwell grouped NVFP4 MoE prefill path; setting it on also enables it on `sm_100`. | `src/ops/gemm_blackwell.cu` |
| `EXTENSA_GDN_WY_V4` | on for Blackwell | Boolean. Gated DeltaNet chunkwise WY prefill v4 kernel; off falls back to v3. | `include/extensa/models/qwen4_moe/gdn_prefill_v4.cuh` |
| `EXTENSA_QSA_QMMA_SF` | on for Blackwell | Boolean. `QMMA.SF` scaled tensor-core path for QSA attention. | `src/models/qwen4_moe/ops_qsa_common.cuh` |
| `EXTENSA_PLE_FUSED` | on | `=0` disables the fused PLE prefill path. | `src/models/qwen4_moe/engine_prefill.cpp` |
| `EXTENSA_DECODE_GRAPH` | off | Boolean. Captures and replays per-layer CUDA graphs for decode. | `src/models/qwen4_moe/decode_graph.cpp` |
| `EXTENSA_PDL` | on (only effective on `sm_90`+) | Boolean. Programmatic dependent launch between kernels. | `src/core/memory.cu` |
| `EXTENSA_MOE_STREAM8` | on for Blackwell | Boolean. Streams decode MoE experts in groups of eight. | `src/ops/gemv_moe_nvfp4_decode.cu` |
| `EXTENSA_LMHEAD_TOPK_PIPE` | on | Boolean. Pipelined `lm_head` top-k. | `src/ops/gemv_q6_lmhead.cu` |
| `EXTENSA_CPU_THREADS` | physical-core count from topology discovery | Worker threads for CPU-side MoE experts. `qwen4_moe`: at least 1, clamped to the hardware thread count. `inkling2_mini`: 1–64. Setting it also turns off the hybrid thread-count auto-probe. | `src/models/qwen4_moe/engine_init.cpp`, `src/models/inkling2_mini/engine.cpp` |
| `EXTENSA_CPU_SPIN_MODE` | `auto` | How CPU workers wait: `auto`, `hybrid`, `short`, `tpause` (also `umwait`, `waitpkg`) or `legacy`. Unknown values mean `auto`. | `src/ops/cpu_nvfp4.cpp`, `src/ops/cpu_nvfp4_kernels.cpp` |
| `EXTENSA_PCORE_SPIN_US` | 35 | Microseconds a P-core busy-spins before a low-power wait. CPU pool: 0–20000; decode device join: clamped to 0–500. | `src/ops/cpu_nvfp4_kernels.cpp`, `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_CPU_DOWN_PF16` | on | Boolean. FP16 prefetch for the CPU expert down projection. | `src/ops/cpu_nvfp4.cpp` |
| `EXTENSA_CPU_HYBRID_AUTO` | on | Boolean. Lets the CPU pool probe P-core/E-core thread counts on hybrid CPUs. | `src/ops/cpu_nvfp4.cpp` |

## Speculation and DFlash2

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_SPEC_RELAXED` | off | Relaxed speculative acceptance, same syntax as `--spec-relaxed`: `1`/`on`/`true` = 0.5/1.2, `TAU` or `TAU/H`, `0`/`off` disables. `--spec-relaxed` overrides it. Output is no longer exactly the target distribution. | `src/models/qwen4_moe/spec_tree.cpp` |
| `EXTENSA_DFLASH_REANCHOR` | off | Boolean. Opt-in ReAnchor: reuses rejected-row target state to re-anchor DFlash2 proposals after a one-token insertion shift. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_SAM_SKIP_DRAFT` | on | Boolean. Skips drafter runs when the suffix automaton already has a long enough match. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_SAM_SKIP_MIN_MATCH` | 5 | Match length that triggers a draft skip, clamped to 3–64. Setting it marks the threshold as explicit, so the per-request adaptive threshold is not applied. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_DRAFT_VOCAB` | 40960, or the full vocabulary for multilingual prompts | Fixed drafter vocabulary limit, 0–248320 (0 = full). Setting it turns off online vocabulary widening. | `src/models/qwen4_moe/engine_prefill_cache.cpp`, `src/models/qwen4_moe/engine_decode_spec.cpp` |
| `EXTENSA_SUFFIX_CACHE` | on | Boolean. Suffix-cache drafting. | `include/extensa/models/qwen4_moe/suffix_cache.hpp` |

## Cache and I/O

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_EXPERT_STORE` | `ram` | Expert store mode, `ram` or `mmap` (Linux only). `--expert-store` overrides it. | `src/core/expert_store.cpp` |
| `EXTENSA_EXPERT_STORE_PATH` | auto | Backing file for the mmap expert store. `--expert-store-path` overrides it. | `src/core/expert_store.cpp` |
| `EXTENSA_EXPERT_STORE_MADV` | `random` | `madvise` hint for the mmap expert store: `random`, `normal` or `sequential`. Any other value is an error. | `src/models/qwen4_moe/weights.cpp` |
| `EXTENSA_FAST_LOAD` | on | Boolean. Fast model load and warm reuse of host expert memory. | `src/models/qwen4_moe/weights.cpp`, `src/main.cpp` |
| `EXTENSA_PREFIX_CACHE_DISK_MIB` | `serve`: 2048 when at least 16 GiB of disk is free; otherwise 0 | Disk prefix-cache budget in MiB (`0` disables). `--prefix-cache-disk-mib` overrides it. Setting either one counts as explicit and turns off the automatic `serve` default. | `src/core/radix_prefix_cache.cpp`, `src/main.cpp` |
| `EXTENSA_PREFIX_CACHE_DIR` | XDG cache directory | Disk prefix-cache directory. `--prefix-cache-dir` overrides it. | `src/core/radix_prefix_cache.cpp` |
| `EXTENSA_PREFIX_CACHE_WRITE_MODE` | `lazy` | `lazy` keeps prefixes in RAM during active turns and flushes on idle, sleep, shutdown or eviction; `eager` writes every turn. Any other value is an error. | `src/core/radix_prefix_cache.cpp` |
| `EXTENSA_PREFIX_LOGIT_CACHE` | on | `=0` disables the prefix logit cache. | `src/models/qwen4_moe/engine_cache.cpp` |
| `EXTENSA_VISION_MAX_TOKENS` | 0 | Qwen4 per-image merged token budget. Zero or invalid values preserve automatic sizing. Clamped to model minimum and existing context/VRAM limits. For 2x2 merging, 256 tokens fit 1024 NPU patches. Lower limits can obscure small text. Does not change HTTP decode limits. | `src/models/qwen4_moe/engine_prefill_cache.cpp` |
| `EXTENSA_MULTIMODAL_CACHE` | on | `0`, `false` or `off` disables caching of image encodings. | `src/models/qwen4_moe/engine_prefill_cache.cpp` |
| `EXTENSA_KV_NVME_SPILL` | on | `=0` disables spilling KV pages to NVMe. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_KV_SPILL_DIR` | prefix-cache directory, else `kv-spill` next to the default prefix-cache directory | Directory for the KV spill file (created `0700`). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_IOURING_TIMEOUT_MS` | 10000 | `io_uring` read timeout in ms, capped at 600000. | `src/core/io_uring_store.cpp` |
| `EXTENSA_IOURING_WORKERS` | auto (from core count) | `io_uring` worker count. Prefill I/O threads: 1–16. Kernel `io-wq` workers: 1–32. | `src/core/io_uring_store.cpp` |
| `EXTENSA_PLE_MT_URING` | on | `=0` disables the multi-threaded `io_uring` PLE prefill reader. | `src/core/io_uring_store.cpp` |

## Vision and experimental backends

The NPU keys only take effect in builds configured with `--enable-npu-vision`. The iGPU keys only take effect with `--enable-vk-igpu`.

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_NPU_VISION` | off | `1`, `true`, `yes`, `on` or `auto` runs the vision encoder on the Intel NPU through OpenVINO. | `src/models/qwen4_moe/vision_npu.cpp` |
| `EXTENSA_NPU_VISION_PREC` | `w8a16` | NPU vision precision: `fp16`/`f16`, otherwise W8A16. | `src/models/qwen4_moe/vision_npu.cpp` |
| `EXTENSA_NPU_VISION_MAX_PATCHES` | 2048 | Largest number of patches per image on the NPU, clamped to 256–3200. | `src/models/qwen4_moe/vision_npu.cpp` |
| `EXTENSA_NPU_VISION_CACHE_DIR` | `$XDG_CACHE_HOME/extensa/npu-vision` (`~/.cache/...`); `%LOCALAPPDATA%\extensa\npu-vision` on Windows | OpenVINO compiled-model cache directory. | `src/models/qwen4_moe/vision_npu.cpp` |
| `EXTENSA_IGPU` | off | Boolean. Enables the Vulkan iGPU NVFP4 MoE co-processor. Not supported with `--expert-store mmap`. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_IGPU_MIN_U` | 8 | Smallest number of CPU-side unique experts in a decode step before work is offloaded to the iGPU, 2–64. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_IGPU_FRAC` | 0.45 | Fraction of those CPU-side experts sent to the iGPU, above 0.05 and up to 1.0. | `src/models/qwen4_moe/engine_init.cpp` |

## Diagnostics and overrides

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_CUDA_SYNC_TIMEOUT_MS` | 120000 | Watchdog for host waits on the GPU, in ms; `0` disables it. | `src/core/memory.cu` |
| `EXTENSA_PCIE_SYSFS` | on | `=0` skips reading the PCIe link speed from sysfs. | `src/core/memory.cu` |
| `EXTENSA_LOAD_PROFILE` | off | Boolean. Prints model-load timing. | `src/models/qwen4_moe/weights.cpp` |
| `EXTENSA_MOE_SUBPROFILE` | off | Any value except empty or one starting with `0` prints a per-stage MoE prefill timing breakdown. | `src/models/qwen4_moe/engine_prefill.cpp` |
| `EXTENSA_QSA_SUBPROFILE` | off | Exactly `1` prints a per-stage QSA prefill timing breakdown. | `src/models/qwen4_moe/engine_prefill.cpp` |
