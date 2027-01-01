<p align="center">
  <img src="assets/descartes-extensa-hero.png" alt="Extensa — Descartes halftone banner" width="100%">
</p>

<p align="center">
  <em>"This world, that is, the whole universe of corporeal substance, has no limits to its extension."</em><br>
  — René Descartes, <em>Principles of Philosophy</em>, Part II, §21 (1644)
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-222222?style=flat-square" alt="Apache-2.0"></a>
  <a href="https://github.com/dialectmaterial/extensa/releases/latest"><img src="https://img.shields.io/github/v/release/dialectmaterial/extensa?style=flat-square&color=222222&label=release" alt="Latest Release"></a>
  <a href="configure.py"><img src="https://img.shields.io/badge/CUDA-sm__61%20%E2%86%92%20sm__121a%20%C2%B7%208%20GB%20VRAM-222222?style=flat-square" alt="CUDA sm_61 to sm_121a · 8 GB VRAM"></a>
</p>

<p align="center">
  <a href="https://extensa.run">Website</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#components">Components</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#contributing--help-wanted">Contributing</a> ·
  <a href="README_ZH.md">中文</a>
</p>

**Extensa** is a local AI coding stack for **Qwen4-35B-A3B** and **Mistral 5 / NemoChonk-Nano-95B-A7B**: native C++/CUDA engine, coding LoRA, and speculative drafters built to run locally from raw Hugging Face safetensors. Up to **2,557 tok/s** single-user code editing and **4,365 tok/s** combined across 32 parallel streams on an RTX 5090, **432 tok/s** on an 8 GB laptop GPU on Qwen4-35B-A3B at 131K context, plus **NemoChonk-Nano-95B-A7B** on 8–32 GB GPUs with zero repacking.

<a id="components"></a>

![Three components. One system.](assets/stack-system.png)

- **01 · [Extensa Engine](https://github.com/dialectmaterial/extensa):** Native C++/CUDA runtime that loads raw Hugging Face weights directly with no conversion. Scales from an 8 GB laptop GPU to a 32 GB workstation, serving OpenAI, Anthropic, and Gemini APIs.
- **02 · [Extensa Coding LoRA](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA):** A 45 MiB coding adapter trained from scratch to keep long agent sessions on track, cutting 30-turn coding loops and finishing tasks 22% faster at zero extra VRAM.
- **03 · [Extensa Drafter](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2):** A quantization-aware speculative drafter verified losslessly against the target model, nearly tripling 8 GB laptop decode speed (`2.73×`) and tuned to pair with the Coding LoRA.

[`v1.2.0`](https://github.com/dialectmaterial/extensa/releases/tag/v1.2.0) ships prebuilt dual-model Linux and Windows binaries (`qwen4_moe,mistral5` for `sm_86`, `sm_89`, `sm_120a`) adding **continuous batching** (`--max-concurrency` up to `C=32` at **4,059–4,365 tok/s** greedy / **3,264–3,370 tok/s** sampled on RTX 5090, `C<=4` Elastic Tail Pool on 8 GB GPUs, OpenAI `n=K` group fork + `logprobs`, and **71 ms** short-turn prefill preemption), **`< 9 ms` bit-exact LoRA hot-swap** (`--lora-hotswap`), **Qwen4 `V=16/32` wide verify** (**2,480–2,557 tok/s** greedy code edits on RTX 5090), **Mistral 5 `L-1` DMA prefetch**, **`extensa setup aider`**, and opt-in standalone Vulkan (`--vulkan` from source).

## Quick Start

Linux x86_64 · NVIDIA RTX 30, 40, or 50 GPU with 8 GB+ VRAM · 16 GB+ RAM (32 GB recommended) · ~56 GB free disk

```bash
# 1. Install Extensa v1.2.0, base model, Coding LoRA, and Drafter
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.2.0/install.sh | bash -s -- --preset coding

# 2. Start the server (in terminal A)
~/.local/bin/extensa serve ~/.local/share/extensa/base \
  --ctx 131072 --lazy-start --idle-sleep 300 \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8

# 3. Connect Pi (in terminal B)
~/.local/bin/extensa setup pi --ctx 131072 --apply
```

Serves on `http://127.0.0.1:8087` (`qwen4-35b-a3b`) one request at a time by default; pass `--max-concurrency 32` (32 GB GPUs) or `--max-concurrency 4` (8 GB GPUs) for shared-prefix continuous batching, and `--lora-hotswap` for `< 9 ms` live adapter swapping. Connect Pi, OpenCode, Oh My Pi, Codex CLI, Claude Code, or Aider with `extensa setup <agent> --ctx 131072 --apply`, monitor live telemetry with `extensa top`, or run `extensa doctor` to check your setup.

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8087" ANTHROPIC_API_KEY="local-extensa"
export OPENAI_BASE_URL="http://127.0.0.1:8087/v1"  OPENAI_API_KEY="local-extensa"
export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:8087" GEMINI_API_KEY="local-extensa"
```

### Quick Start — Mistral 5 / NemoChonk-Nano-95B-A7B

The same `v1.2.0` binary (Linux `.tar.gz` or Windows `.zip`) runs **NemoChonk-Nano-95B-A7B** straight from raw Hugging Face safetensors with zero offline repacking:

```bash
# 1. Install the dual-model v1.2.0 binary only (skip Qwen4 weights)
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.2.0/install.sh | bash -s -- --binary-only

# 2. Download raw Hugging Face safetensors (plus optional 0-KV DFly2 drafter)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview    --local-dir ~/.local/share/extensa/nemochonk
hf download sharar-project/NemoChonk-Nano-95B-A7B-DFly2 --local-dir ~/.local/share/extensa/nemochonk-dfly2

# 3. Serve on http://127.0.0.1:8087 (OpenAI, Anthropic & Gemini APIs)
~/.local/bin/extensa serve ~/.local/share/extensa/nemochonk \
  --dflash ~/.local/share/extensa/nemochonk-dfly2 \
  --ctx 131072 --lazy-start --idle-sleep 300
```

`--dense-mode auto` automatically chooses `hybrid` on `>= 20 GiB` GPUs (`KLD <= 0.025` vs BF16 gold) and `selective-s2` on `< 20 GiB` GPUs (pass `--dense-mode hybrid` to override). On Windows, unpack `extensa-windows-x86_64-sm_<arch>.zip` from [GitHub Releases](https://github.com/dialectmaterial/extensa/releases/tag/v1.2.0) and run `extensa.exe serve` with the same flags.

### Build from source

For older or datacenter NVIDIA GPUs (`sm_61`–`sm_80`, `sm_90a`/`sm_100a`/`sm_121a`), native [Windows](docs/WINDOWS.md), or standalone Vulkan (`--vulkan`):

```bash
# Exact v1.2.0 release source (dual-model Qwen4 + Mistral 5 / NemoChonk Nano)
git clone --branch v1.2.0 https://github.com/dialectmaterial/extensa.git && cd extensa
python3 configure.py --models=qwen4_moe,mistral5 && ninja   # or --models=qwen4_moe / --models=mistral5 / --vulkan
```

<details>
<summary>Exact system requirements, manual downloads, setup details &amp; Windows MSVC</summary>

- **Prebuilt `v1.2.0` binaries (Linux `.tar.gz` &amp; Windows `.zip`, `sm_86`, `sm_89`, `sm_120a`, dual-model `qwen4_moe,mistral5`):**
  - **OS & CPU:** Linux x86_64 (`glibc 2.39+`, Ubuntu 24.04+), CPU with `AVX2`, `FMA`, and `F16C` (`AVX-VNNI` auto-detected).
  - **System libraries:** `liburing2` and `libpcre2-8-0`.
  - **RTX 30 (`sm_86`) & RTX 40 (`sm_89`):** NVIDIA driver **570+** with **CUDA 12.8 runtime & cuBLAS**.
  - **RTX 50 (`sm_120a`):** NVIDIA driver **580+** with **CUDA 13.1 runtime & cuBLAS**.
- **Runtime defaults & low-RAM hosts:** `--spec-window 8` and `--kv-mode auto` are defaults (`auto` selects `int4` on `<= 10 GB` GPUs at `--ctx >= 32768` and `int8` on `>= 12 GB` GPUs). Pass `--kv-mode int4` to reproduce the INT4 benchmarks below, add `--expert-store mmap` on `< 30 GB` RAM Linux hosts (`install.sh` includes it automatically; allow ~75 GB free disk), and pass `--buffered-ple` on filesystems without `O_DIRECT` (ZFS, overlayfs, tmpfs, WSL2). Omit `--lora` to run plain base weights.
- **Agent setup details:** Both `serve` and `setup` default to 16,384 tokens — pass `--ctx 131072` to `setup` to match the command above. `extensa setup` previews changes by default (`--dry-run`), writes atomically with `0600` permissions on POSIX, refuses to overwrite conflicting entries unless `--force` is passed, and parses JSON strictly (JSONC comments are rejected cleanly). Supports `--list`, `--check`, and `--uninstall` for `pi`, `omp` (`~/.omp/agent/models.yml`, falling back to legacy `models.json`), `claude-code`, `codex`, `opencode`, and `aider` (`~/.aider.conf.yml`). Pass `--api-key-file PATH` to `extensa serve` for server-side authentication.
- **Manual downloads (without `install.sh`):** Use `hf` (`huggingface_hub >= 0.34`), or Python-free `./install.sh --binary-only` and `./install.sh --fetch base|lora|dflash2-b8`:
  ```bash
  hf download RadixArk/Qwen4-35B-A3B-NVFP4                  --local-dir ~/.local/share/extensa/base
  hf download dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA    --local-dir ~/.local/share/extensa/lora
  hf download dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2 --local-dir ~/.local/share/extensa/dflash2-b8
  ```
- **Headless & Linux build deps** (CUDA 13.0+ for Blackwell source builds — 13.1+ for `sm_120a` release parity, 13.4+ for Blackwell MoE L2 hints — or 12.x for `sm_61`–`sm_89`; pass `--cuda-arch=89 --portable` for headless builds; `g++` C++20, `python3` for `configure.py` only):
  - Arch / Omarchy: `sudo pacman -S ninja liburing pcre2`
  - Ubuntu / Debian: `sudo apt install ninja-build liburing-dev libpcre2-dev`
  - Fedora: `sudo dnf install ninja-build liburing-devel pcre2-devel`
- **Windows (native MSVC + Ninja + IOCP — avoid WSL2 for full speed; walkthrough in [`docs/WINDOWS.md`](docs/WINDOWS.md)):** Open an x64 Native Tools Command Prompt for VS 2022:
  ```bat
  vcpkg install pcre2:x64-windows-static
  python configure.py --models=qwen4_moe,mistral5 --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
  ninja
  build\extensa-test.exe --cpu-only
  ```
  For a dynamic `/MD` build, install `pcre2:x64-windows` and omit `--static`.

</details>

## Benchmarks

**Qwen4-35B-A3B** (`131K` context, 4-bit `NVFP4-g16 + RHT-256` KV, `7.3 GB` peak VRAM on the 8 GB laptop; `v1.2.0` adds `V=16/32` wide verify, `C=1..32` continuous batching with `100.0%` batch parity at `mean_kld = 2.86e-05`, `71.2 ms` short-turn preemption under 32K prefill, and `8.5–8.8 ms` bit-exact LoRA hot-swap):

| Qwen4-35B-A3B Workload | RTX 5090 (32 GB) | RTX 5060 Laptop (8 GB) |
|---|---:|---:|
| **Batched rollouts (`C=32` greedy / `T=0.7`)** | **4,059–4,365 tok/s** *(3,264–3,370 `T=0.7`)* | **`C<=4` Elastic Pool** *(191 ms TTFT)* |
| **Code editing (`V=16/32` wide verify, `T=0`)** | **2,480–2,557 tok/s** *(+83–88% vs `V=8`)* | **391 tok/s** *(peak 432, `V=8`)* |
| **Code editing (`V=8`, `T=0` / `T=0.7`)** | **1,481 tok/s** *(peak 1,542)* | **391 tok/s** *(peak 432)* |
| **Coding from scratch** | **825–892 tok/s** | **235–243 tok/s** |
| **General chat** | **631–690 tok/s** | **154 tok/s** *(peak 208)* |
| **Long-context prefill (15.7K)** | **29,482 tok/s** *(peak 29,641)* | **5,947 tok/s** *(peak 5,973)* |
| **Live LoRA hot-swap (`--lora-hotswap`)** | **8.5–8.8 ms apply / 1.9 ms revert** *(bit-exact)* | Supported (`0 ms` decode tax) |

**Mistral 5 / NemoChonk-Nano-95B-A7B (`v1.1.0`–`v1.2.0`)** directly from raw Hugging Face safetensors (`0 B` offline repack, Blackwell `sm_120a` FP4 prefill, `v1.2.0` `L-1` zero-weight DMA prefetch `+6.3%` `tlwu` / `+11.1%` repeated to `530.4 tok/s` on RTX 5090, zero-permanent-VRAM Pixtral 1.67B vision):

| NemoChonk-Nano-95B-A7B Workload | RTX 5090 (32 GB) | RTX 5060 Laptop (8 GB) |
|---|---:|---:|
| **Code editing (`Lookup` + `SAM` cascade)** | **660 tok/s** *(peak 662)* | **33.4 tok/s** *(14.5 tok/r)* |
| **Warm Math (`tlwu` DFlash2, `T=0`)** | **320 tok/s** *(272 plain)* | **42.8 tok/s** *(peak 46.7)* |
| **Coding & general (`T=0` / `T=1.0`)** | **239–266 tok/s** *(248 unseen)* | **27–43 tok/s** |
| **Long-context prefill (30K FP4)** | **18,532 tok/s** *(1.62 s)* | **2,619 tok/s** *(11.5 s)* |
| **128K `sharar` 0-KV DFly2 decode / prefill** | **71.5 / 15,199 tok/s** | **14.9 / 2,024 tok/s** |

All decode speeds use exact lossless verification (`--spec-relaxed` off), and both models pass numerical fidelity (`Qwen4` INT4 KV KLD `0.02119`/`0.02136 <= 0.025`; `NemoChonk-Nano-95B` RTX 5090 hybrid KLD `0.01641 <= 0.025`). Full dual-GPU receipts live in [`docs/HISTORY.md`](docs/HISTORY.md), and full Qwen4 drafter/coding-agent evaluations live on the [Extensa Drafter](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2) and [Extensa Coding LoRA](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA) model cards.

<details>
<summary><strong>Verification, reproduction &amp; methodology</strong></summary>

### Persistent Server Sweeps (`v1.0.0`, `ctx=131072`, lossless `--spec-relaxed` OFF)

Measured on a persistent `extensa serve` process with local CUDA 13.5 source builds of `v1.0.0` (`effort=off`, default `EXTENSA_SUFFIX_CACHE=1`):

- **RTX 5090 (32 GB) — Code editing (`6` file edits × 512 tok):**
  - `INT4 KV` (`22,868 MiB` peak): **`1,481.2 tok/s`** weighted mean / **`1,542.1 tok/s`** peak at `T=0.0` (`7.21` tok/round); **`1,447.8 tok/s`** mean / **`1,477.9 tok/s`** peak at `T=0.7`.
  - Default `--kv-mode auto` (`INT8 KV`, `23,524 MiB` peak): **`1,471.5 tok/s`** mean / **`1,525.9 tok/s`** peak at `T=0.0`; **`1,448.8 tok/s`** mean / **`1,520.5 tok/s`** peak at `T=0.7`.
- **RTX 5090 (32 GB) — Single-turn coding & chat (`SUFFIX=0`, `INT4 KV`):**
  - 512-token coding: **`886.7 tok/s`** greedy (`T=0.0`), **`846.5 tok/s`** sampled (`T=0.7`).
  - 6-prompt coding probe (`T=0.7`, 256 tok): `782.9 tok/s` (`3.52` tok/round) base vs **`824.5 tok/s`** (`+5.3%`, `3.72` tok/round) with Coding LoRA.
  - 12-prompt overall probe (`T=0.7`, 6 coding + 6 chat): `685.4 tok/s` (`3.02` tok/round) base vs **`715.1 tok/s`** (`+4.3%`, `3.15` tok/round) with Coding LoRA.
- **RTX 5090 (32 GB) — Cold prefill scaling (`T=0.0`, unique prefix per run):**
  - `INT4 KV`: `2K` **`19.7K`** · `4K` **`25.7K`** · `8K` **`29.0K`** · `12K` **`29.2K`** · `15.7K` **`29,482 tok/s`** mean / **`29,641 tok/s`** peak (`534.8 ms`).
  - Default `INT8 KV`: `15.7K` **`28,027 tok/s`** mean (`28,224` peak, `562.6 ms`).
- **RTX 5060 Laptop (8 GB, `INT4 KV`, `7,320 MiB` peak):**
  - 2-turn code edits (`4` edits × 512 tok): **`390.6 tok/s`** mean / **`432.3 tok/s`** peak at `T=0.0` (`10.39` tok/round); **`394.0 tok/s`** mean / **`411.3 tok/s`** peak at `T=0.7` (`7.37` tok/round).
  - Single-turn coding (`6` prompts × 512 tok): **`243.3 tok/s`** mean / **`290.5 tok/s`** peak at `T=0.0`; **`234.6 tok/s`** mean / **`246.4 tok/s`** peak at `T=0.7`.
  - General chat (`tools/suites/chat_6prompt.json`, `6` prompts × 256 tok, `ctx=1048576`, `kv_mode=int4`, lossless): **`153.6 tok/s`** avg / **`200.5 tok/s`** peak at `T=0.7`; **`150.1 tok/s`** avg / **`208.3 tok/s`** peak at `T=0.0`.
  - Cold prefill scaling: `4K` **`5,175 tok/s`** · `8K` **`5,743 tok/s`** · `15.7K` **`5,947 tok/s`** persistent / **`5,973 tok/s`** CLI (`5,782.5` cold expert profile / `5,973.2` warm expert profile, full cold prefix, `7,318 MiB` peak).

### Dual-GPU Verification (`reproduce_v1.sh`, full `v1.0.0` stack)

Cold single-process CLI verification via [`scripts/reproduce_v1.sh`](https://github.com/dialectmaterial/extensa/blob/v1.0.0/scripts/reproduce_v1.sh) (`ctx=131072`, `kv_mode=int4`, `--lora` + `--dflash`, `EXTENSA_SUFFIX_CACHE=0`, lossless `--spec-relaxed` OFF; Tracks 1–2 time a single prompt of 256 generated tokens with `effort=off`):

| Metric (`reproduce_v1.sh`, full `v1.0.0` stack) | RTX 5090 (32 GB VRAM) | RTX 5060 Laptop (8 GB VRAM) |
|---|---:|---:|
| Plain decode (`B=1`, `T=0.0`, no drafter) | 416.83 tok/s | 85.37 tok/s |
| **With Extensa Drafter (`T=0.0`, greedy)** | **759.63 tok/s (1.82×)** | **232.67 tok/s (2.73×)** |
| **With Extensa Drafter (`T=0.7`, sampled)** | **706.41 tok/s** | **254.36 tok/s** |
| Tokens/round (`T=0.0` / `T=0.7`) | 3.70 / 3.39 | 3.43 / 3.92 |
| Acceptance (`accepted / proposed`, `T=0.0` / `T=0.7`) | 60.2% / 56.5% | 63.2% / 69.3% |
| KLD vs BF16-dense + NVFP4-MoE + INT8 KV gold (`3,321` rows, mean gate `<= 0.025`) | **PASS** (`0.01966` / p95 `0.0911` / max `1.1423` · top-1 `95.6%`, top-5 `99.94%`) | **PASS** (`0.02131` / p95 `0.0965` / max `1.6330` · top-1 `96.1%`, top-5 `100.0%`) |
| Peak VRAM (`ctx=131072`) | 22,792 MiB | 7,318 MiB |
| Lazy-start / idle-sleep VRAM (wake time) | 0 / 0 MiB (~2 s) | 0 / 0 MiB (~4 s) |

Reproduce from the `v1.0.0` tag (rebuild at `v1.0.0` or pass `--bin ~/.local/bin/extensa`; `--kv-mode int4` is passed explicitly since `reproduce_v1.sh` defaults to `auto`):

```bash
git checkout v1.0.0
./scripts/reproduce_v1.sh \
  --bin ~/.local/bin/extensa \
  --model ~/.local/share/extensa/base \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8 \
  --kv-mode int4 --ctx 131072
```

### Coding LoRA Showdown (`lora-showdown-v1`)

Measured on RTX 5090 (pre-`v1.0.0` 5-tap build, 60 held-out coding tasks across Pi, Claude Code, and Codex): [Extensa Coding LoRA](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA) leaves **Pass@1 unchanged (`71.7%` base vs `70.0%` 2-seed LoRA)** while cutting 30-turn cap failures from **7/60 → 0/60** on the same build (`p = 0.013`) and **16/180 → 1/120** across all base runs combined (`p = 0.002`, approximate because repeats share the same 60 tasks across two engine builds), lowering unpaired median solve time **−22%** (`82.3 s → 64.3 s`), and raising full-run draft acceptance **+6.2%** (`3.54 → 3.76 tok/round`) with 0 MiB extra persistent VRAM.

### Verification Methodology & Scope

- **CUDA 13.5 local build vs CUDA 13.1 release tarball:** All `v1.0.0` GPU receipts above were measured on local **CUDA 13.5 source builds** of `v1.0.0`. Prebuilt `sm_120a` GitHub Release tarballs compile on CUDA 13.1, where optional Blackwell MoE L2 hints (`EXTENSA_L2_HINTS`, requiring CUDA 13.4+) stay compiled out; build `v1.0.0` from source on CUDA 13.4+ to enable them.
- **What lossless & KLD mean:** With `--spec-relaxed` off, speculative verification preserves the exact output distribution of the deployed quantized model (individual sampled runs can still differ at `T>0`). The KLD row measures engine dense-weight and INT4 KV quantization drift against a reference pass (`EXTENSA_DENSE_BF16=1`, BF16 dense weights + INT8 KV, with routed MoE experts kept in NVFP4), not drafter error.
- **Determinism scope:** Determinism applies specifically to `dump-logits` all-VRAM batched prefill. Hybrid layouts, decode, and speculative verification can vary between runs.
- **Reproducible tools & prefill checks:** The `extensa` inference binary itself has no Python runtime; KLD scoring in `reproduce_v1.sh` uses `python3`. On `v1.2.0` (Linux or Windows CUDA), use [`tools/extensa_gate.py`](tools/extensa_gate.py) (`--calibrate-roofs`, `batch-identity`, `evolve`), [`tools/bench_suite.py`](tools/bench_suite.py) (`--frozen-profile`), [`tools/bench_ab.py`](tools/bench_ab.py) (`A/B/B/A` with `--dflash-a/-b` and `--extra-args-a/-b`), [`tools/eval_kld.py`](tools/eval_kld.py) (`mean`/`p95`/`max` + `mean_tv`/`cvar1_tv`/`flips_1nat`/`flips_p90`), [`tools/bench_vs_nimblechonk.py`](tools/bench_vs_nimblechonk.py), and [`tools/lora_eval_gate.py`](tools/lora_eval_gate.py). Prefill checks in `./build/extensa-test` compare batched INT8 attention against FP64 and decode outputs; see the [KLD release gate](docs/STABILITY.md#numerical-fidelity-gate) and two-part [prefill fidelity gate](docs/STABILITY.md#prefill-fidelity).
- **CI & local hardware disclosure:** CI compiles Linux CUDA 12.8 `sm_75`/`sm_86` (dual `qwen4_moe,mistral5`) and `sm_89` (`qwen4_moe`, `mistral5`, dual `qwen4_moe,mistral5`, plus `--enable-npu-vision` and `--enable-vk-igpu`), CUDA 13.1 `sm_120a` (`qwen4_moe,mistral5`), and standalone `--vulkan` with shader validation, and runs CPU/loopback tests on Linux (including ASan/UBSan/TSan) and Windows (4 CUDA MSVC configs including dual `qwen4_moe,mistral5`, plus standalone `--vulkan`). There is no GPU CI runner yet — all GPU receipts above and in [`docs/HISTORY.md`](docs/HISTORY.md) were measured on two local machines (RTX 5060 Laptop 8 GB and RTX 5090 32 GB).

</details>

## How It Works

- **8 GB laptops to 32 GB workstations, straight from safetensors:** Keeps hot experts and dense layers in VRAM, runs cold misses across CPU cores from host RAM or `mmap` in parallel, and streams per-layer embeddings directly from NVMe, with zero model conversion.
- **Lossless speculative decoding:** Pairs the quantization-aware [Extensa Drafter](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2) with prompt-lookup suffix reuse and exact block verification, accelerating coding and chat without altering the target model's output distribution.
- **Zero-VRAM LoRA merging:** Merges PEFT adapters like [Extensa Coding LoRA](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA) directly into dense BF16 weights on load, adding zero persistent VRAM and zero decode overhead.
- **Elastic 1M context & quiet on-demand serving:** Demand-pages KV cache in 1K-token blocks with automatic RAM/NVMe spill and prefix caching, loads on demand, and frees VRAM when idle.

<details>
<summary><strong>CLI reference, HTTP endpoints, environment knobs &amp; experimental backends</strong></summary>

### Subcommands & One-Shot Examples

```bash
./build/extensa generate ~/.local/share/extensa/base \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8 \
  --prompt "Write a C++20 lock-free ring buffer." --effort low --temp 0.0 --max-tokens 512

./build/extensa doctor
./build/extensa top --once
./build/extensa inspect ~/.local/share/extensa/base --ctx 16384
./build/extensa tokenize ~/.local/share/extensa/base --prompt "Hello"
./build/extensa dump-logits ~/.local/share/extensa/base --prompt-file prompt.txt --rows-from 0 --out out.f32
./build/extensa --version
./build/extensa-test              # full unit & GPU parity suite (--cpu-only for host-only)
```

### Core CLI Flags (`serve`, `generate`, `setup`)

| Flag | Default | Description |
|---|---|---|
| `--dflash <dir>` | none | Path to DFlash2 drafter checkpoint (`dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2` or compatible upstream DFlash2). A load failure warns and disables speculation |
| `--lora <dir>` / `--lora-scale <F>` | none / `1.0` | Merge a PEFT LoRA adapter (e.g. `dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA`) on-load (0 MiB persistent extra VRAM or decode overhead after merge; transient staging is freed during load) |
| `--lora-allow-unapplied` | off | Skip unsupported routed-expert tensors and validate all remaining LoRA targets |
| `--ctx <N>` | `16384` | Maximum context length (elastic demand-paged KV + host/NVMe spill up to `1M`) |
| `--kv-mode auto\|int8\|int4` | `auto` | Auto-selects `int4` on `<= 10 GB` VRAM at `--ctx >= 32768`, else `int8` |
| `--spec-window <N>` / `--spec-relaxed <TAU[/H]>` | `8` / off | Max DFlash2 verify window (suffix cache widens to `16` at `T=0.0`); opt-in non-exact relaxed accept |
| `--effort <level>` | `low` | Reasoning effort: `off\|none\|disabled`, `minimal\|low`, `medium\|high`, `xhigh\|max`, or `[0,1]` (Qwen4 folds to 4 levels) |
| `--expert-profile <PATH>` | XDG cache | Override warm expert profile path (default `$XDG_CACHE_HOME/extensa/warm-cache/<model>[_<lora>]-<hash>.bin`, legacy read fallback `<model_dir>/.extensa-warm-cache.bin`) |
| `--deterministic-promotions` | off | Opt-in synchronous expert promotions drain during `generate` (removes cache-timing races; does not guarantee bit-exact text across batched GPU reductions) |
| `--rows-from <N>` | `0` | Write logit rows `>= N` only in `dump-logits` (shrinks long-context dumps) |
| `--temp` / `--top-p` / `--top-k` / `--rep-penalty` / `--seed` | `0.0` (`0.7` serve) / `0.95` / `40` / `1.0` / `42` | On-GPU sampling and deterministic Philox4x32-10 RNG controls |
| `--json-object` / `--json-schema <PATH>` | off | Compiled PDA grammar enforcement with forced-token speculation (`generate`) |
| `--max-concurrency <N>` / `--prefill-chunk <N>` | `1` / `512` | Experimental (`v1.2.0`): shared-prefix continuous batching (`C=1..32` on all-VRAM GPUs, hard-capped `C<=4` Elastic Tail Pool on 8 GB GPUs) and chunked prefill yield size (`serve`) |
| `--lora-hotswap` | off | Experimental (`v1.2.0`): enable loopback-only `POST /internal/lora/swap` for `< 9 ms` bit-exact live LoRA swapping without restarting (`serve`) |
| `--host` / `--port` / `--model-name` | `127.0.0.1` / `8087` / `qwen4-35b-a3b` | Server bind address, port, and advertised `/v1/models` ID (`serve`) |
| `--api-key-file <PATH>` / `--cors-origin <ORIGIN>` | none / off | Constant-time Bearer / `x-api-key` auth on `/v1/*` and `/metrics` (plus `x-goog-api-key` / `?key=` on `/v1beta/*`); opt-in CORS |
| `--lazy-start` | off | Listen immediately and load on the first inference request |
| `--idle-sleep <SEC>` | `0` (off) | Release `100%` of VRAM after `SEC` idle seconds (retains host expert RAM by default for fast wake; `EXTENSA_SLEEP_RETAIN_RAM=0` in `v1.1.0` or `EXTENSA_FAST_LOAD=0` in `v1.0.0` frees host RAM on sleep); auto-wake on request |
| `--sse-keepalive-ms <N>` | `15000` | SSE `: keepalive` comment period during cold load and streaming prefill (`0` disables, `serve`) |
| `--prefix-cache-disk-mib <N>` / `--prefix-cache-dir <PATH>` | auto (`2048` in `serve` if `>= 16 GiB` free) | Lazy page-deduped NVMe Radix Prefix Cache (`0` to disable; `$XDG_CACHE_HOME/extensa/prefix-cache`) |
| `--expert-store ram\|mmap` / `--expert-store-path <PATH>` | `ram` | Linux-only `mmap` fallback for `< 30 GB` RAM hosts (e.g. 16 GB laptops; `MADV_WILLNEED` prefetched) |
| `--vram-headroom <MiB>` / `--ple-cache-mb <N>` | `64` / auto | VRAM desktop reserve and in-RAM PLE row cache (1–256 MiB) |
| `--buffered-ple` / `--direct-ple` | auto | Force buffered or direct PLE reads for `load-test`, `generate` and `serve` |
| `setup <agent> [--dry-run\|--apply\|--check\|--uninstall]` | `--dry-run` | Wire `pi`, `omp`, `claude-code`, `codex`, `opencode`, or `aider` (`--force`, `--url`, `--model`, `--provider`, `--api-key`, `--ctx`, `--config-path`) |
| `top [--url URL] [--interval-ms N] [--once]` | `http://127.0.0.1:8087` | Live terminal telemetry monitor polling `GET /metrics` (`--host`, `--port`, `--api-key-file`, `--once` snapshot) |

Qwen4 automatically uses buffered PLE reads with RAM-backed experts when the host has at least 48 GiB total RAM and 32 GiB available (and on `v1.0.0`, also at `>= 28 GiB` total RAM when all experts fit on `>= 24 GiB` GPUs). The row cache defaults to 256 MiB under those conditions. With `--direct-ple`, mmap experts or less memory, it defaults to 64 MiB (8 MiB below 24 GiB total RAM). Use `--ple-cache-mb` to set the size independently.

### HTTP Endpoints (`extensa serve`)

- `POST /v1/chat/completions` — OpenAI Chat Completions (SSE streaming with prefill `: keepalive` comments, `<think>` separation, `reasoning_effort`, `n=K` group fork, `logprobs` / `top_logprobs`, streaming `tool_calls`, forced `tool_choice`, `response_format` JSON / JSON Schema with XGrammar-2 async Jump-Forward, exact SSE `stop` sequences).
- `POST /v1/responses` — OpenAI Responses API (used by Codex CLI).
- `POST /v1/messages` & `POST /v1/messages/count_tokens` — Anthropic Messages API (SSE event stream with prefill `: keepalive` comments, `thinking`, `output_config.effort`, streaming `tool_use` / `tool_result`, multimodal inputs, `x-api-key` auth).
- **Gemini (`/v1beta`):** `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent`, `:countTokens`, `GET /v1beta/models`, and `GET /v1beta/models/{model}` — Gemini content, inline images, function calls, and JSON schemas (`?alt=sse` for SSE or streamed JSON array; `x-goog-api-key` or `?key=` auth; point Gemini CLI at the server root with `GOOGLE_GEMINI_BASE_URL`; `thinkingLevel` overrides `thinkingBudget`: `-1` server default, `0` off, `1–1024` low, `1025–4096` medium, larger high; Qwen4 folds medium into high).
- `POST /v1/tokenize` — Tokenize a `prompt` or `messages` payload (returns token IDs and count).
- `POST /v1/cache/flush` & `POST /v1/cache/clear` — Flush dirty Radix Prefix Cache leaves to NVMe v3 disk cache, or clear RAM (and optional `{"disk": true}`) prefix caches.
- `POST /v1/memory` — Cooperative VRAM lending (`{"lend_mib": N}`; enabled on backends wiring `hooks.lend_memory`, currently standalone `--vulkan`).
- `POST /internal/lora/swap` — Experimental (`v1.2.0`, opt-in `--lora-hotswap`, loopback-only): hot-swap or revert a PEFT LoRA adapter in `< 9 ms` without restarting the server (bit-exact vs cold `--lora`).
- `GET /v1/models` — Non-blocking model metadata plus `capabilities` (`version: 1`, `kv_vram_cap_pages`, `kv_page_tokens`; the two KV fields are `null` while asleep/unhealthy).
- `GET /metrics` — Live JSON telemetry (VRAM slots, hit rates, speculation stats, prefix-cache dedup, `capabilities`).
- `GET /health` · `GET /` — Non-blocking liveness and sleep-state probe.

### Key Environment Overrides & Experimental Backends

- Runtime tuning: `EXTENSA_CPU_THREADS`, `EXTENSA_DENSE_BF16=1` (gold KLD reference), `EXTENSA_VRAM_HEADROOM_MIB`, `EXTENSA_MAX_VRAM_SLOTS`, `EXTENSA_KV_NVME_SPILL`, `EXTENSA_PREFIX_CACHE_WRITE_MODE=lazy|eager`, `EXTENSA_IOURING_WORKERS`.
- **Experimental backends (OFF by default, opt-in at configure time, no CI hardware coverage):**
  - **Standalone Vulkan 1.3 (`configure.py --vulkan`, or `--vulkan-test-only`):** runs `qwen4_moe` without CUDA or a Vulkan SDK (dynamic `libvulkan` / `vulkan-1.dll` loading + embedded SPIR-V) on discrete Vulkan 1.3 GPUs with 32-lane compute subgroups, FP16, INT16/64, buffer device address, and host-visible coherent VRAM — targeting AMD RDNA 2/3 and cross-vendor Vulkan 1.3 cards (8 GB+ VRAM with host-RAM expert caching, 5-tap DFlash2, vision, `lm_head` LoRA, disk system-prompt cache, `generate`, `serve`, `dump-logits`, `tokenize`, and `check`). Originally contributed by [@ulrikadam](https://github.com/ulrikadam) in [Perlia](https://github.com/ulrikadam/perlia) (Apache-2.0). Discrete cards with fixed 64-lane subgroups and no `shaderFloat16` (AMD Polaris) fall back to a compatibility SPIR-V set selected at start (`sg=64compat`); verified for correctness on an RX 480 8 GB, not tuned for speed. Linux & Windows CI compile coverage only.
    ```bash
    python3 configure.py --vulkan      # on Windows, add --pcre2-dir <prefix>
    ninja                              # builds ./build/extensa and ./build/extensa-vulkan-test
    ./build/extensa check              # verify discrete Vulkan 1.3 device suitability
    ./build/extensa serve <model_dir>  # optional: --dflash <5-tap_dflash_dir>
    ```
  - Intel NPU Vision (`configure.py --enable-npu-vision`, `EXTENSA_NPU_VISION=1`): runs Qwen4 ViT via runtime-loaded `libopenvino_c.so` with `0 MiB` VRAM.
  - Vulkan iGPU MoE (`configure.py --enable-vk-igpu`, `EXTENSA_IGPU=1`): offloads a fraction of CPU MoE misses to an integrated GPU (`subgroupSize=32`); CI compile coverage only.

</details>

## Contributing / Help Wanted

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full guide. Two easy ways to help:

- **No GPU needed** — browse [`no-gpu-needed`](https://github.com/dialectmaterial/extensa/issues?q=is%3Aissue+is%3Aopen+label%3Ano-gpu-needed) and [`good first issue`](https://github.com/dialectmaterial/extensa/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) for server, CLI, `extensa setup`, docs, and test work. Build with the CUDA toolkit (`nvcc`) and run host-only tests:
  ```bash
  python3 configure.py --models=qwen4_moe --cuda-arch=89 --portable
  ninja
  ./build/extensa-test --cpu-only
  ```
- **Have hardware we don't own?** — RTX 20/30/40, GTX 10-series, AMD Vulkan, Windows, or 16 GB RAM hosts are hugely helpful — check [`help wanted`](https://github.com/dialectmaterial/extensa/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) or share a benchmark in [GitHub Discussions](https://github.com/dialectmaterial/extensa/discussions).

## Documentation & License

- [`EXTENSA_STYLE.md`](EXTENSA_STYLE.md) — engineering principles, roofline rules, and verification discipline
- [`README_ZH.md`](README_ZH.md) — 简体中文文档 (Simplified Chinese README)
- [`docs/STABILITY.md`](docs/STABILITY.md) — frozen `v1.0.0` CLI/HTTP/fidelity contract plus `v1.1.0` Mistral 5 & `v1.2.0` experimental batching/hot-swap features
- [`docs/WINDOWS.md`](docs/WINDOWS.md) — native Windows (MSVC + Ninja + IOCP) build, run, and tuning guide
- [`docs/ENV.md`](docs/ENV.md) — full `EXTENSA_*` environment variable reference
- [`SECURITY.md`](SECURITY.md) — trust model, network exposure, and vulnerability reporting
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — build, test, and verification receipt requirements
- [`llms.txt`](llms.txt) — concise machine-readable onboarding guide for agents and tools
- [`AGENTS.md`](AGENTS.md) — architecture principles, build/test commands, and source map
- [`docs/HISTORY.md`](docs/HISTORY.md) — chronological milestone log and release receipts
- [`docs/SM61_DP4A_REPORT.md`](docs/SM61_DP4A_REPORT.md) — independent Pascal `sm_61` (GTX 1080) report
- [Hugging Face Collection](https://huggingface.co/collections/dialectmaterial/extensa-v100-local-qwen4-35b-a3b-coding-stack-6b364d0c2d943a79cb6232ae)

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for architectural acknowledgments.
