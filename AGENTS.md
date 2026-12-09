# Extensa — Agent Guide

## Principles
- **Zero Python at runtime:** Single native C++20 + CUDA (`sm_120a`) binary built via `python3 configure.py && ninja`.
- **Raw safetensors first:** Never require proprietary repacking; load Hugging Face safetensors directly (with optional on-load FP8 dense packing for 8 GB VRAM).
- **Compile-time model specialization:** Keep `core/` and `ops/` model-agnostic via C++20 templates instantiated per model shape (`--models=qwen4_moe`). Never pay virtual dispatch inside the token loop.
- **TigerStyle discipline:** Release-active invariants (`EXTENSA_ASSERT`), explicit memory arenas, zero hidden allocations in hot paths.

## Build & Test
- Configure: `python3 configure.py --models=qwen4_moe` (auto-detects `/opt/cuda` or `/usr/local/cuda`, `sm_120a`).
- Build: `ninja` (produces `./build/extensa` and `./build/extensa-test`).
- Unit tests: `./build/extensa-test`
- Real-model Phase 1 verification (requires RTX 5060 + `~/.local/share/models/qwen4-35b-a3b-nvfp4`):
  - `./build/extensa inspect ~/.local/share/models/qwen4-35b-a3b-nvfp4`
  - `./build/extensa tokenize ~/.local/share/models/qwen4-35b-a3b-nvfp4 --prompt "Write a Python function to merge two sorted linked lists. <think>"`
  - `./build/extensa load-test ~/.local/share/models/qwen4-35b-a3b-nvfp4`

## Hardware Target (Primary Workstation)
- NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120a`, 26 SMs, 8 GiB GDDR7, 32 MiB L2, 384 GB/s, PCIe Gen5 x8)
- Intel Core Ultra 7 255H (16 cores, AVX-VNNI, 30 GiB RAM)
- NVMe SSD (`liburing` async reads for 19.07 GiB FP8 PLE table)

## Optimization Discipline & Reference Library
- **Reference library:** Consult [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization) (`https://inference-optimization.lxe.co/api/techniques`) before designing new CUDA kernels, quantization layouts, PCIe/offload schedules, or speculative decoding levers.
- **Local roadmap & graveyard:** Check [`docs/ROADMAP.md`](docs/ROADMAP.md) for current phase targets/kill lines and [`docs/DEAD_ENDS.md`](docs/DEAD_ENDS.md) so you never repeat a verified trap.
- **2-critic pre-code check:** Before writing optimization code, review the proposal from two adversarial angles: (1) hardware bottleneck & trap check (115W power cap, DDR5 CPU/PCIe contention, register/SMEM occupancy, KLD/parity) and (2) portability & rollback check (`sm_61`/`sm_75`/`sm_86`/`sm_89`/`sm_120a`, `inkling2_mini`, Windows MSVC, clean env toggle).
- **Predict → Confirm → Kill:** State a quantitative predicted gain (ms or tok/s) and a hard kill line before coding. Confirm via **interleaved `A/B/B/A` paired runs** using [`tools/bench_ab.py`](tools/bench_ab.py) (baseline the noise floor with `--aa` first, enforce `--min-gain-ms`, verify `KLD <= 0.025` or bit-exactness where required). If a lever misses its kill line, revert it and record the result in `docs/DEAD_ENDS.md`.

## Releases & Git Hygiene
- **Cut GitHub releases at milestones:** After a meaningful batch of user-facing features, platform ports, or major performance/architecture milestones lands on `main` (with green CI), create an annotated semver tag (`vX.Y.Z`) and publish a GitHub Release (`gh release create`) summarizing the changes since the previous tag.
- **No AI co-author trailers:** Do not add `Co-Authored-By:` or session trailers for AI agents/models to commit messages, and strip them when merging external PRs if present.
