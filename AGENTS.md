# Extensa — Contributor & Agent Guide

## Principles
- **Zero Python at runtime:** Single native C++20 + CUDA binary built via `python3 configure.py && ninja`.
- **Raw safetensors first:** Never require proprietary repacking; load Hugging Face safetensors directly (with optional on-load FP8 dense packing for 8 GB VRAM).
- **Qwen4-MoE-first, compile-time model selection:** `qwen4_moe` is the sole model target. `--models=...` selects model sources and defines at configure time; there is no virtual dispatch inside the token loop.
- **TigerStyle discipline:** Release-active invariants (`EXTENSA_ASSERT`), explicit memory arenas, zero hidden allocations in hot paths.

## Build & Test
- Configure: `python3 configure.py --models=qwen4_moe` (auto-detects CUDA and GPU architecture `sm_61`–`sm_120a`, or pass `--cuda-arch=89 --portable`).
- Build: `ninja` (produces `./build/extensa` and `./build/extensa-test`).
- Experimental backends are opt-in at configure time and OFF by default: `--vulkan` / `--vulkan-test-only` (standalone CUDA-free Vulkan 1.3 discrete-GPU backend using dynamic Vulkan loading and embedded SPIR-V, no Vulkan SDK required; Linux & Windows CI compile coverage), `--enable-npu-vision` (Intel NPU vision via OpenVINO C API, `vision_npu.cpp`), and `--enable-vk-igpu` (Vulkan iGPU NVFP4 MoE co-processor, `vk_igpu_nvfp4.cpp`; Linux CI compile coverage). None of the experimental backends have GPU CI hardware coverage.
- Unit tests: `./build/extensa-test` (CPU-only subset: `./build/extensa-test --cpu-only`). Test temp paths are isolated per PID, so `--cpu-only` is safe to run concurrently across worktrees.
- Real-model sanity checks (requires GPU + local `Qwen4-35B-A3B-NVFP4` directory):
  - `./build/extensa inspect <model_dir>`
  - `./build/extensa tokenize <model_dir> --prompt "Write a Python function to merge two sorted linked lists."`
  - `./build/extensa load-test <model_dir>`

## Source Map
One row per file or directory; public headers mirror `src/` under `include/extensa/`. Model code is compiled only for the models passed to `--models=`.

| Path | Owns |
|---|---|
| `src/main.cpp` | CLI entry: `inspect`, `tokenize`, `load-test`, `generate`, `dump-logits`, `serve`, `setup`, `--help`, `--version` |
| `src/main_vulkan.cpp` | Standalone `--vulkan` CLI entry (no CUDA): `generate`, `dump-logits`, `serve`, `tokenize`, `check` |
| `src/extensa.manifest` | Windows UTF-8 activeCodePage manifest embedded by `--vulkan` MSVC builds |
| `src/core/` | Shared runtime: safetensors loader, device memory arenas (`memory.cu`), expert store (RAM/mmap), `io_uring`/IOCP NVMe reads, radix prefix cache, JSON |
| `src/core/agent_setup.cpp`, `include/extensa/core/agent_setup.hpp` | Zero-dependency `extensa setup` CLI helper (`pi`, `omp`, `claude-code`, `codex`, `opencode`; dry-run, atomic `0600` apply, conflict guard, check, uninstall) |
| `src/ops/` | Shared CUDA/CPU compute plus Qwen4-specific kernels, grouped below |
| `src/ops/gemv_q6.cu` | Q6 decode GEMV: single/batch-8 tensor-core GEMVs, gather, fused GDN/QSA input projections, `hc` down/up Q6 paths |
| `src/ops/gemv_q6_lmhead.cu` | Q6 `lm_head`: argmax/top-k, bit-plane repack and registry, screened `lm_head` |
| `src/ops/gemv_moe_nvfp4_decode.cu` | NVFP4 MoE expert GEMVs for decode (small token counts) |
| `src/ops/gemv_moe_nvfp4_prefill.cu` | NVFP4 grouped MoE prefill kernels (N=32 direct-FP16 path plus tier-2 `n64`/`n128` FP4 tensor-core kernels) |
| `src/ops/gemm.cu` | `BlasContext`: cuBLAS/`cublasLt` BF16 and FP8 GEMMs, Q6/FP8/MXFP8 dequant, `sm_61`/`sm_75` workspaces |
| `src/ops/gemm_blackwell.cu` | Blackwell prefill accelerators: L2 discard, `QMMA.SF` FP8 dense GEMM, grouped NVFP4 prefill |
| `src/ops/gemv_fp8_bf16.cu`, `gemv_dense_nvfp4.cu` | FP8/BF16 dense GEMVs; fused NVFP4 shared expert |
| `src/ops/gemv_sm61.cu` | Pascal (`sm_61`) INT8 fallback kernels |
| `src/ops/cpu_nvfp4.cpp` | `CpuNvfp4Pool`: hybrid CPU expert worker pool, stage dispatch, decode/prefill miss execution |
| `src/ops/cpu_nvfp4_kernels.cpp` | CPU topology discovery and pinning, spin/low-power wait knobs, SC6 scale packing and expert scale flags |
| `src/ops/fp8_pack.cu` | On-load FP8 dense packing |
| `src/ops/vk_igpu_nvfp4.cpp`, `src/ops/vk_api.hpp`, `src/ops/vk_*_spv.hpp`, `src/ops/shaders/` | Vulkan 1.3 dynamic loader, GLSL compute shaders, and embedded SPIR-V (`--enable-vk-igpu` for iGPU MoE co-processor; `--vulkan` / `--vulkan-test-only` for standalone discrete Vulkan) |
| `src/models/qwen4_moe/` | Qwen4 MoE model (primary target), grouped below |
| `src/models/qwen4_moe/engine_init.cpp` | `Qwen4Engine::init`/`reset`/`release`: VRAM layout, PLE cache sizing, KV pages, NVMe spill |
| `src/models/qwen4_moe/engine_prefill.cpp` | `forward_prefill_gpu`: megabatch plan, prefill VRAM layout, MoE split between GPU and CPU |
| `src/models/qwen4_moe/engine_prefill_cache.cpp` | `prefill_cached`, prefix lookup, `forward_batch`, multimodal prefill and image encoding |
| `src/models/qwen4_moe/engine_decode.cpp` | `forward_token`/`forward_chunk`, `resolve_and_run_moe`, hyper-connection reads |
| `src/models/qwen4_moe/engine_decode_spec.cpp` | `speculative_step` and verify-state rollback |
| `src/models/qwen4_moe/engine_cache.cpp` | Prefix logit cache, disk prefix cache, round promotions, PLE fetch cache |
| `src/models/qwen4_moe/decode_graph.cpp` | `DecodeGraphManager`: per-layer CUDA graph capture/replay (`DecodeGraphKey` in `decode_graph.hpp`) |
| `src/models/qwen4_moe/ops_qsa_indexer.cu` | QSA decode indexer: key append, top-k select (radix/GVR), verify tail snapshot |
| `src/models/qwen4_moe/ops_qsa_decode.cu` | QSA decode attention: Q/K/V prep with RMSNorm + partial RoPE into INT8/INT4 KV, gated GQA decode, branch KV compaction |
| `src/models/qwen4_moe/ops_qsa_prefill.cu` | QSA prefill: indexer key append/score/radix select, INT4 tensor-core windowed attention |
| `src/models/qwen4_moe/ops_gdn.cu` | Gated DeltaNet: conv, recurrent window, chunkwise WY prefill, state commit |
| `src/models/qwen4_moe/ops_hc_ple.cu` | Hyper-connections, MoE router, gated shared expert, PLE dequant/conv, argmax and repetition penalty |
| `src/models/qwen4_moe/dflash2.cpp`, `dflash2_ops.cu`, `spec_tree.cpp` | DFlash2 drafter and speculation trees |
| `src/models/qwen4_moe/weights.cpp`, `config.cpp`, `lora*.{cpp,cu}` | Weight loading/packing, config parsing, LoRA |
| `src/models/qwen4_moe/vk_layers.cpp`, `vk_model.cpp`, `vk_layers_spv.hpp`, `vk_read_ahead.hpp`, `vk_engine.cpp` | Standalone Vulkan 1.3 Qwen4 MoE layers, VRAM/RAM expert cache, background read-ahead, DFlash2 drafter, vision encoder, and HTTP server adapter (`--vulkan` / `--vulkan-test-only`) |
| `src/models/qwen4_moe/vision.cpp`, `vision_ops.cu`, `vision_npu.cpp` | Vision encoder; `vision_npu.cpp` is built only with `--enable-npu-vision` |
| `src/server/` | OpenAI/Anthropic-compatible HTTP server (`http_server.cpp`), Anthropic protocol, tool calling, JSON grammar |
| `src/tokenizer/` | tiktoken-style BPE tokenizer (`tiktoken_bpe.cpp`, PCRE2) |
| `src/core/cache_paths.hpp` | Shared `extensa_cache_root()` & XDG warm-profile path builder (optional LoRA key, legacy fallback) |
| `tests/` | `extensa-test` sources: `test_main.cpp` (CLI/agent_setup/warm-path tests + registry), `test_core_server_{cache,protocol,serve}.cpp` (CPU-only), `test_qwen4_kernels_{phase,graph}.cpp` & `test_qwen4_phases_{vision_lora,decode,prefill,track}.cpp` (GPU parity), `test_prefill_qsa.cu`; standalone Vulkan suite: `vulkan_test.hpp`, `test_vulkan_*.cpp` (`extensa-vulkan-test`); `test_configure.py` (unittest) |
| `tools/` | Dev-only Python verification harnesses: `bench_ab.py` (A/B/B/A judge), `bench_suite.py` (chat + long-context suite, `suites/`), `eval_kld.py` (deterministic KLD + `p95`/`max` over `dump-logits`), `lora_eval_gate.py` (LoRA release gate) |
| `.github/workflows/` | `ci-linux.yml` (CUDA 12.8/13.1, `--vulkan` + shader validation, tool/env self-tests), `ci-windows.yml` (3 CUDA MSVC configs + `--vulkan`), `release.yml` (tag-triggered draft Linux tarballs) |
| `scripts/` | `check_env_docs.py` (enforces `docs/ENV.md` parity with `EXTENSA_*` reads), `build_vk_router.py` (rebuilds embedded Vulkan SPIR-V headers from `src/ops/shaders/*.comp` via `glslc` + `spirv-val`) |
| `docs/` | `STABILITY.md`, `WINDOWS.md`, `ENV.md`, `HISTORY.md`, `SM61_DP4A_REPORT.md` (plus root `CONTRIBUTING.md`, `SECURITY.md`) |

## Verification & PR Hygiene
- Keep changes portable across `sm_61`, `sm_75`, `sm_86`, `sm_89`, `sm_120a`, Linux (`--asan --ubsan`), and Windows MSVC.
- Verify numerical fidelity with `tools/eval_kld.py` (`KLD <= 0.025` vs BF16 + INT8 KV gold) and paired speedups with `tools/bench_ab.py`.
- Keep commit messages clean without AI `Co-Authored-By:` or session trailers.
