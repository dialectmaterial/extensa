# Extensa — Contributor & Agent Guide

## Principles
- **Zero Python at runtime:** Single native C++20 + CUDA binary built via `python3 configure.py && ninja`.
- **Raw safetensors first:** Never require proprietary repacking; load Hugging Face safetensors directly (with optional on-load FP8 dense packing for 8 GB VRAM).
- **Dual-model, compile-time selection:** Supports `qwen4_moe` (default) and `mistral5` (or both via `--models=qwen4_moe,mistral5`). `--models=...` selects model sources and defines at configure time; there is no virtual dispatch inside the token loop.
- **TigerStyle discipline:** Release-active invariants (`EXTENSA_ASSERT`), explicit memory arenas, zero hidden allocations in hot paths.

## Build & Test
- Configure: `python3 configure.py --models=qwen4_moe,mistral5` (defaults to `--models=qwen4_moe`; also supports single-model `--models=mistral5`; auto-detects CUDA and GPU architecture `sm_61`–`sm_120a`, or pass `--cuda-arch=89 --portable`).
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
| `src/main.cpp`, `src/cli_top.cpp` | CLI entry (`inspect`, `tokenize`, `load-test`, `generate`, `dump-logits`, `serve`, `doctor`, `top`, `setup`, `--help`, `--version`) and live `extensa top` telemetry monitor |
| `src/main_vulkan.cpp` | Standalone `--vulkan` CLI entry (no CUDA): `generate`, `dump-logits`, `serve`, `tokenize`, `check` |
| `src/extensa.manifest` | Windows UTF-8 activeCodePage manifest embedded by `--vulkan` MSVC builds |
| `src/core/` | Shared runtime: safetensors loader, `RuntimeConfig` & env parsers (`runtime_config.cpp`), generic image codecs (`image_codec.cpp`), device memory arenas (`memory.cu`), expert store (RAM/mmap), `io_uring`/IOCP NVMe reads, radix prefix cache, JSON |
| `src/core/kit/`, `include/extensa/kit/` | Zero-overhead model-agnostic Extensa Kit building blocks: unified on-load PEFT LoRA merger & fresh-scale MXFP8/Q6 requantizer (`lora_merger.{hpp,cpp}`, `lora_merger_ops.cu`); zero-virtual speculative/lookup core (`spec_lookup.{hpp,cpp}`, `spec_cost.{hpp,cpp}`, `spec_tree.{hpp,cpp}`, `spec_verify.{hpp,cu}`); two-pass deterministic arena binder (`workspace_binder.hpp`), zero-`std::function` CUDA graph manager (`cuda_graph_manager.{hpp,cpp}`), concept-checked generic CLI runner (`model_runner.hpp`), and policy-templated MoE cache/warm-profile/mailbox core (`moe_cache.{hpp,cpp}`, `moe_mailbox.hpp`) |
| `include/extensa/graph/` | Header-only zero-vtable C++20 static model graph (`state_traits.hpp`, `concepts.hpp`, `static_block.hpp`, `static_engine.hpp`) layered above `kit/` and `ops/` with `PagedKv`, `FixedRecurrent`, and `BlockCausalKv` traits |
| `include/extensa/core/traced_sampler.hpp` | Header-only traced sampler (repetition penalty, tempered top-k/top-p truncation, seed + history stream) shared by the server's `sample_with_top_logprobs` and the Qwen4 batch engine so C=1 and C>1 logprobs match |
| `include/extensa/core/dispatch_counters.hpp` | Zero-CUDA-dependency kernel-dispatch proof counters emitted on `--profile` and asserted by `tools/extensa_gate.py` |
| `src/core/setup/`, `include/extensa/core/agent_setup.hpp` | Zero-dependency `extensa setup` CLI helper (`pi`, `omp`, `claude-code`, `codex`, `opencode`, `aider`; dry-run, atomic `0600` apply, conflict guard, check, uninstall) |
| `src/ops/` | Shared CUDA/CPU compute (`OPS_GROUPS` in `configure.py`) plus POD views (`include/extensa/ops/tensor_views.hpp`) and shared generic kernels (`activations.cu`, `norms.cu`, `sampling_ops.cu`, `moe_routing.cu`), grouped below |
| `src/ops/gemv_q6.cu`, `gemv_q6_batch32.cu` | Q6 decode/verify GEMV: single/batch-8/batch-32 tensor-core GEMVs, DP4A path, gather, fused GDN/QSA input projections, `hc` down/up Q6 paths |
| `src/ops/gemv_q6_lmhead.cu`, `gemv_q2_lmhead.cu` | Q6 `lm_head` (argmax/top-k, bit-plane repack and registry, screened `lm_head`) and opt-in 2-bit screened `lm_head` for Mistral 5 |
| `src/ops/gemv_moe_nvfp4_decode.cu` | NVFP4 MoE expert GEMVs for decode (small token counts) |
| `src/ops/gemv_moe_nvfp4_prefill.cu` | NVFP4 grouped MoE prefill kernels (`N=32` direct-FP16 path; Blackwell FP4 tensor-core grouped prefill lives in `gemm_blackwell.cu`) |
| `src/ops/gemv_moe_mxfp4.cu`, `gemv_moe_mxfp4_decode_tc.cu` | MXFP4 routed MoE expert kernels for Mistral 5 prefill (V1/V2 W4A8 grouped) and decode/verify (FP16-TC `f16tc` + SIMT fallback) |
| `src/ops/gemm.cu` | `BlasContext`: cuBLAS/`cublasLt` BF16 and FP8 GEMMs, Q6/FP8/MXFP8 dequant, `sm_61`/`sm_75` workspaces |
| `src/ops/gemm_blackwell.cu` | Blackwell prefill accelerators: L2 discard, `QMMA.SF` FP8 dense GEMM, grouped NVFP4 prefill |
| `src/ops/gemv_fp8_bf16.cu`, `gemv_dense_nvfp4.cu` | FP8/BF16 dense GEMVs; fused NVFP4 shared expert |
| `src/ops/gemv_sm61.cu`, `gemv_sm61_stub.cpp` | Pascal (`sm_61`) INT8 fallback kernels (non-`sm_61` `build/extensa` links the stub; `build/extensa-test` links `gemv_sm61.cu`) |
| `src/ops/cpu_nvfp4.cpp`, `cpu_mxfp4.cpp` | `CpuNvfp4Pool` and Mistral 5 `CpuMxfp4Pool`: hybrid CPU expert worker pools, stage dispatch, decode/prefill miss execution |
| `src/ops/cpu_nvfp4_kernels.cpp` | CPU topology discovery and pinning, spin/low-power wait knobs, SC6 scale packing and expert scale flags |
| `src/ops/fp8_pack.cu` | On-load FP8 dense packing |
| `src/ops/vk_igpu_nvfp4.cpp`, `src/ops/vk_api.hpp`, `src/ops/vk_*_spv.hpp`, `src/ops/shaders/` | Vulkan 1.3 dynamic loader, GLSL compute shaders, and embedded SPIR-V (`--enable-vk-igpu` for iGPU MoE co-processor; `--vulkan` / `--vulkan-test-only` for standalone discrete Vulkan) |
| `src/models/qwen4_moe/` | Qwen4 MoE model (primary target), grouped below |
| `src/models/qwen4_moe/engine_init.cpp` | `Qwen4Engine::init`/`reset`/`release`: VRAM layout, PLE cache sizing, KV pages, NVMe spill |
| `src/models/qwen4_moe/engine_prefill.cpp` | `forward_prefill_gpu`: megabatch plan, prefill VRAM layout, MoE split between GPU and CPU |
| `src/models/qwen4_moe/engine_prefill_cache.cpp` | `prefill_cached`, prefix lookup, `forward_batch`, multimodal prefill and image encoding |
| `src/models/qwen4_moe/engine_decode.cpp`, `engine_decode_moe.cpp` | `forward_token`/`forward_chunk` per-layer helpers, hyper-connection reads, and isolated MoE decode routing/dispatch (`resolve_and_run_moe*`, device-join) |
| `src/models/qwen4_moe/engine_decode_spec.cpp` | `speculative_step` and verify-state rollback |
| `src/models/qwen4_moe/engine_cache.cpp` | Prefix logit cache, disk prefix cache, round promotions, PLE fetch cache |
| `src/models/qwen4_moe/decode_graph.cpp` | `DecodeGraphManager`: thin Qwen4 adapter over `kit::CudaGraphManager` (`DecodeGraphKey` in `decode_graph.hpp`) |
| `src/models/qwen4_moe/ops_qsa_indexer.cu` | QSA decode indexer: key append, top-k select (radix/GVR), verify tail snapshot |
| `src/models/qwen4_moe/ops_qsa_decode.cu` | QSA decode attention: Q/K/V prep with RMSNorm + partial RoPE into INT8/INT4 KV, gated GQA decode, branch KV compaction |
| `src/models/qwen4_moe/ops_qsa_prefill.cu` | QSA prefill: indexer key append/score/radix select, INT4 tensor-core windowed attention |
| `src/models/qwen4_moe/ops_gdn.cu` | Gated DeltaNet: conv, recurrent window, chunkwise WY prefill, state commit |
| `src/models/qwen4_moe/ops_hc_ple.cu` | Hyper-connections, Qwen4 fused MoE sister-ops, gated shared expert, and PLE dequant/conv (generic norms/activations/routing/sampling live in `src/ops/`) |
| `src/models/qwen4_moe/dflash2.cpp`, `dflash2_ops.cu` | DFlash2 drafter (`spec_tree.hpp`, `suffix_cache.hpp` delegate to `extensa::kit`) |
| `src/models/qwen4_moe/weights.cpp`, `config.cpp` | Weight loading/packing, config parsing (`lora.hpp` delegates to `kit::LoraMerger`) |
| `src/models/qwen4_moe/vk_layers.cpp`, `vk_model.cpp`, `vk_layers_spv.hpp`, `vk_read_ahead.hpp`, `vk_engine.cpp` | Standalone Vulkan 1.3 Qwen4 MoE layers, VRAM/RAM expert cache, background read-ahead, DFlash2 drafter, vision encoder, and HTTP server adapter (`--vulkan` / `--vulkan-test-only`) |
| `src/models/qwen4_moe/vision.cpp`, `vision_ops.cu`, `vision_npu.cpp` | Vision encoder; `vision_npu.cpp` is built only with `--enable-npu-vision` |
| `src/models/mistral5/` | Mistral 5 MoE model (`--models=mistral5`), grouped below |
| `src/models/mistral5/engine_init.cpp`, `engine_prefill.cpp`, `engine_decode.cpp` | `Mistral5Engine`: `kit::WorkspaceBinder` VRAM layout, LRU/DMA expert cache, bulk/chunk prefill, decode/verify loops, `kit::CudaGraphManager` GDP + dynamic-pos dense DSA CUDA graphs, speculative step |
| `src/models/mistral5/ops_gdp.cu` | Gated Delta Product (GDP): conv, recurrent decode/verify, FP16-TC 2-pass chunkwise WY prefill (`gdp_wy_prep_v2`/`gdp_wy_scan_v2`) |
| `src/models/mistral5/ops_dsa.cu` | DeepSeek Sparse Attention (DSA) for Mistral 5: `QMMA.SF` indexer, GVR top-k, MQA prefill and decode |
| `src/models/mistral5/ops_wide_res.cu` | Wide residual projections (`ops_moe_m5.hpp` delegates generic MoE routing/norms/activations to `src/ops/`) |
| `src/models/mistral5/mtp.cpp`, `mtp_fast_draft.cpp` | Multi-Token Prediction (MTP) drafter and fast draft vocab pruning (`lookup_drafter.hpp` delegates to `extensa::kit::LookupDrafter`) |
| `src/models/mistral5/config.cpp`, `weights.cpp`, `lora.cpp` | Mistral 5 config parsing, safetensors/MXFP4/MXFP8/Q6 weight loading & packing, LoRA |
| `src/server/` | OpenAI/Anthropic/Gemini-compatible HTTP server (`http_server.cpp`, including `/v1/tokenize`, `/v1/cache/{flush,clear}`, `/v1/memory`), Anthropic/Gemini/Mistral protocols, tool calling, JSON grammar |
| `src/tokenizer/` | tiktoken-style BPE + Mistral Tekken tokenizer (`tiktoken_bpe.cpp`, PCRE2, chat templates & tool syntax for Qwen4 and Tekken) |
| `include/extensa/core/detail/cache_paths.hpp` | Shared `extensa_cache_root()` & XDG warm-profile path builder (optional LoRA key, legacy fallback) |
| `tests/` | `test_main.cpp` registers the `extensa-test` cases. `cpu/` covers host runtime, CLI, setup, server, tokenizers and model logic. `gpu/` covers CUDA kernels and engine integration. `support/` holds shared fixtures and the registry runner (`--cpu-only`, `--filter <substr>`, `--list`). Standalone Vulkan tests (`vulkan_test.hpp`, `test_vulkan_*.cpp`) and configure generation tests (`test_configure.py`) live at the root. |
| `tools/` | Dev-only Python verification harnesses: `extensa_gate.py` (`extensa_gate/`, `test_extensa_gate.py` — roofline calibrator, SOL% preflight, bootstrap CI judge, bloat tax, anti-cheat, `batch_identity`, and `evolve` loop), `bench_ab.py` (A/B/B/A judge), `bench_suite.py` (chat + long-context suite, `suites/`), `bench_vs_nimblechonk.py` (7-suite apples-to-apples Extensa vs NimbleChonk benchmark & quality receipt harness), `eval_kld.py` (deterministic KLD + `p95`/`max` over `dump-logits`), `lora_eval_gate.py` (LoRA release gate), `mistral5_gold_oracle.py` |
| `.github/workflows/` | `ci-linux.yml` (CUDA 12.8/13.1 across `qwen4_moe`, `mistral5`, and dual `qwen4_moe,mistral5`, `--vulkan` + shader validation, tool/env/header/kernel-resource self-tests), `ci-windows.yml` (4 CUDA MSVC configs including dual `qwen4_moe,mistral5` + `--vulkan`), `release.yml` (tag-triggered dual-model `qwen4_moe,mistral5` Linux `.tar.gz` and Windows `.zip` releases) |
| `scripts/` | `check_env_docs.py` (enforces `docs/ENV.md` parity with `EXTENSA_*` reads), `check_headers.py` (standalone `-Werror` header check), `check_kernel_resources.py` (CUDA kernel stack/lmem check), `build_vk_router.py` (rebuilds embedded Vulkan SPIR-V headers from `src/ops/shaders/*.comp` via `glslc` + `spirv-val`) |
| `docs/` | `STABILITY.md`, `WINDOWS.md`, `ENV.md`, `HISTORY.md`, `SM61_DP4A_REPORT.md` (plus root `CONTRIBUTING.md`, `SECURITY.md`) |

## Verification & PR Hygiene
- Keep changes portable across `sm_61`, `sm_75`, `sm_86`, `sm_89`, `sm_120a`, Linux (`--asan --ubsan`), and Windows MSVC.
- Verify numerical fidelity with `tools/eval_kld.py` (`KLD <= 0.025` vs BF16 + INT8 KV gold) and paired speedups with `tools/bench_ab.py`.
- Keep commit messages clean without AI `Co-Authored-By:` or session trailers.
