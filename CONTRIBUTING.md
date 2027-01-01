# Contributing to Extensa

Extensa is a single native C++20 + CUDA binary with no Python at runtime. Python appears only in `configure.py` and in dev-only tools under `tools/` and `scripts/`. [AGENTS.md](AGENTS.md) has the source map and design principles; [docs/STABILITY.md](docs/STABILITY.md) says which surfaces are frozen.

Non-kernel PRs (server, CLI, `extensa setup`, docs, and tests) only need `--cpu-only` tests — no GPU or verification receipts are required. For inference or kernel PRs targeting hardware you don't own, opening a Draft PR so a maintainer or hardware owner can run the verification receipts is explicitly welcome.

## Build and test without a GPU

Building needs the CUDA toolkit, but not a GPU. The CPU-only test subset runs anywhere:

```sh
python3 configure.py --models=qwen4_moe --cuda-arch=89 --portable
ninja
./build/extensa-test --cpu-only
```

Add `--asan --ubsan` to `configure.py` for a sanitizer build. Test temp paths are isolated per process, so `--cpu-only` runs can share a machine.

Dev tool self-tests (`eval_kld.py` needs NumPy):

```sh
python3 -B tools/eval_kld.py --self-test
python3 -B tools/lora_eval_gate.py --self-test
python3 -B tools/bench_ab.py --self-test
python3 -B tools/bench_suite.py --self-test
python3 -B tools/test_extensa_gate.py
python3 -B scripts/check_kernel_resources.py --self-test
python3 -B scripts/check_headers.py --self-test
python3 -B scripts/check_headers.py
python3 -B scripts/check_env_docs.py --self-test
python3 -B scripts/check_env_docs.py
python3 -B tests/test_configure.py -v
```

`scripts/check_env_docs.py` fails if an `EXTENSA_*` environment variable read in `src/` or `include/` is missing from [docs/ENV.md](docs/ENV.md), or if ENV.md lists one the code no longer reads. Add or remove the row in the same PR as the code change.

## With a GPU

```sh
python3 configure.py --models=qwen4_moe   # auto-detects CUDA and the GPU architecture
ninja
./build/extensa-test                      # full suite, including GPU parity tests
./build/extensa inspect   <model_dir>
./build/extensa load-test <model_dir>
```

On Linux, add `--launcher=ccache` to `configure.py` to cache C++ and CUDA compilations across worktrees (override the shared root with `--ccache-base-dir DIR`).

## GPU and kernel PRs need receipts

CI has no GPU runner: Linux CI compiles `sm_75` (CUDA 12.8: dual `qwen4_moe,mistral5`), `sm_86` (CUDA 12.8: dual `qwen4_moe,mistral5`), `sm_89` (CUDA 12.8: `qwen4_moe`, `mistral5`, dual `qwen4_moe,mistral5`, `--enable-npu-vision`, and `--enable-vk-igpu`), and `sm_120a` (CUDA 13.1: dual `qwen4_moe,mistral5`), plus standalone `--vulkan` with shader validation, and runs CPU-only tests (including ASan/UBSan/TSan); Windows CI compiles `sm_89` and `sm_61` across 4 CUDA MSVC configs (including dual `qwen4_moe,mistral5`) plus standalone `--vulkan` (`sm_121a` does not have CI coverage yet). CI cannot check GPU numerics or speed. A PR that touches a CUDA kernel, a CPU expert kernel, weight packing, KV or cache formats, or anything else on the inference path must include, in the PR description:

1. **Fidelity:** `tools/eval_kld.py` output comparing `dump-logits` from the change against a BF16 weights + INT8 KV gold run on the same prompt IDs. Report mean KLD (must be `<= 0.025`), `p95` and `max`, plus the GPU, model and prompt set.
2. **Speed:** `tools/bench_ab.py` paired A/B/B/A output, old binary as A and the new one as B, on the same machine, with the GPU and settings stated. A change that claims a speedup also needs the A/A noise floor (`--aa`) so the gain can be told apart from noise.
3. **Prefill:** For prefill changes, also run the two-part [prefill fidelity gate](docs/STABILITY.md#prefill-fidelity) with `dump-logits --prefill-stride N` and `tools/eval_kld.py --gold-stride N` against the same full decode gold. Report repeatability (mean KLD `<= 1e-6` and bitwise-identical rows for prefixes `>= 96` tokens on all-VRAM GPUs) and accuracy against gold (stride, mean KLD `<= 0.10`, excess over decode at the same rows `<= 0.07`, `p95`, and `max`). Include prefixes long enough to exercise GPU prefill (at least 96 tokens).

A PR without these receipts can still be reviewed, but it will not be merged until someone with suitable hardware has produced them.

## Portability matrix

Changes must build and behave on all of these:

- CUDA architectures `sm_61` (Pascal, INT8 fallbacks), `sm_75`, `sm_86`, `sm_89`, `sm_120a` (Blackwell), and `sm_121a`. Guard newer instructions by compute capability and keep the older path working.
- Linux with GCC, including an `--asan --ubsan` build, on CUDA 12.8 and 13.1.
- Windows with MSVC.

The experimental backends (`--vulkan`, `--vulkan-test-only`, `--enable-npu-vision`, `--enable-vk-igpu`) are off by default. Changes to them must not affect the default build.

## Style

- TigerStyle: release-active invariants with `EXTENSA_ASSERT`, explicit memory arenas, and no hidden allocations in the token loop.
- Model selection happens at configure time; no virtual dispatch inside the token loop.
- Load Hugging Face safetensors directly; never require a repacked checkpoint.
- A new tuning knob starts as an `EXTENSA_*` environment variable documented in [docs/ENV.md](docs/ENV.md). It becomes a CLI flag, and part of the frozen surface, only once its behaviour has settled.

## Commits and PRs

- Write clear commit messages that say what changed and why.
- Keep commit messages free of AI `Co-Authored-By:` lines and session trailers.
- One logical change per PR. Update the docs that describe the changed behaviour in the same PR.
- Report security problems privately as described in [SECURITY.md](SECURITY.md), not in a public issue or PR.
