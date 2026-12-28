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

**Extensa** runs **Qwen4-35B-A3B** (~36 GB of active weights) on an **8 GB laptop GPU** (200+ tok/s single-stream chat on an RTX 5060 Laptop 8 GB in the `v0.8.0` benchmarks below), straight from raw Hugging Face safetensors. One native C++20/CUDA binary with zero Python at runtime, serving OpenAI, Anthropic and Gemini APIs for your coding agents.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-5060-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmark-5060-light.png">
    <img src="assets/benchmark-5060-dark.png" alt="Extensa v0.8.0 benchmarks on an NVIDIA RTX 5060 Laptop GPU (8 GB)" width="100%">
  </picture>
</p>

## Quick Start

### 1. Install Extensa & download model weights

Grab a prebuilt Linux binary from [Releases](https://github.com/dialectmaterial/extensa/releases/latest) (unpacked as `./extensa`; ships `sm_89` for RTX 40 / Ada with CUDA 12.8 + driver 570+ and `sm_120a` for RTX 50 / consumer Blackwell with CUDA 13.1 + driver 580+, requiring glibc 2.39+ / Ubuntu 24.04+, `liburing`, PCRE2, and an installed CUDA runtime with cuBLAS — RTX 30 and older must build from source), or build from source in three lines (produces `./build/extensa`; **Windows users:** see the native [Windows guide](docs/WINDOWS.md) — avoid WSL2 for full speed):

```bash
git clone https://github.com/dialectmaterial/extensa.git && cd extensa
python3 configure.py --models=qwen4_moe
ninja
```

For a headless build, pass the target architecture explicitly, for example `python3 configure.py --cuda-arch=89` for an RTX 40-series GPU. Automatic detection stops if the driver query fails or reports an unsupported capability.

Pull the raw Hugging Face safetensors with the Hugging Face CLI (`hf`, from `huggingface_hub`) — no GGUF conversion or repacking needed (~44 GB on disk for target shards/metadata + ~2 GB for the optional DFlash2 drafter; omit `--dflash` below if you skip the drafter):

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir ~/.local/share/extensa/base
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/.local/share/extensa/dflash2
```

<details>
<summary>Hardware requirements, Linux distro packages &amp; Windows MSVC build</summary>

- **GPU:** NVIDIA Blackwell (`sm_120a`, primary target; `sm_121a` on x86_64 hosts; `sm_100a`/`sm_103a` B200 builds from source), Hopper (`sm_90a` H100 builds from source), Ada/Ampere (`sm_89`/`sm_86`, plus `sm_80` A100 from source), Turing (`sm_75`), or Pascal (`sm_61` via `__dp4a`, CUDA 12.x), `>= 8 GB` VRAM. Cards with `>= 24 GB` hold all experts in VRAM and automatically free the 16.88 GiB host expert arena.
- **CPU & RAM:** x86_64 with `AVX2` + `FMA` + `F16C` (`AVX-VNNI` auto-detected); 32 GB RAM recommended for 8–16 GB GPUs, or pass `--expert-store mmap` on 16 GB Linux hosts.
- **Storage:** Allow 55 GB of free NVMe space for weights and cache. The installer adds 19 GB for `mmap` on low-RAM hosts and 1 GB for the coding preset. Pass `--buffered-ple` on filesystems without `O_DIRECT` (ZFS, overlayfs, tmpfs, WSL2).
- **Linux build deps** (CUDA 13.0+ for Blackwell source builds — 13.1+ for `sm_120a` release parity — or 12.x for `sm_61`–`sm_89`, `g++` C++20, `python3` for `configure.py` only):
  - Arch / Omarchy: `sudo pacman -S ninja liburing pcre2`
  - Ubuntu / Debian: `sudo apt install ninja-build liburing-dev libpcre2-dev`
  - Fedora: `sudo dnf install ninja-build liburing-devel pcre2-devel`
- **Windows (native MSVC + Ninja + IOCP — full walkthrough in [`docs/WINDOWS.md`](docs/WINDOWS.md)):** Open an x64 Native Tools Command Prompt for VS 2022:
  ```bat
  vcpkg install pcre2:x64-windows-static
  python configure.py --models=qwen4_moe --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
  ninja
  build\extensa-test.exe --cpu-only
  ```
  For a dynamic `/MD` build, install `pcre2:x64-windows` and omit `--static`.

</details>

### 2. Start the local server

From an unpacked prebuilt release archive:

```bash
./extensa serve ~/.local/share/extensa/base \
  --dflash ~/.local/share/extensa/dflash2 \
  --ctx 131072 --idle-sleep 300
```

Or from a source build (`./build/extensa`):

```bash
./build/extensa serve ~/.local/share/extensa/base \
  --dflash ~/.local/share/extensa/dflash2 \
  --ctx 131072 --idle-sleep 300
```

Listens on `http://127.0.0.1:8087` (`qwen4-35b-a3b`), auto-selects `--kv-mode int4` on `<= 10 GiB` GPUs at `--ctx >= 32768` (else `int8`), and releases `100%` of VRAM after 300 s idle (host expert RAM stays cached by default for fast wake; set `EXTENSA_SLEEP_RETAIN_RAM=0` to release host RAM while keeping the fast loader, or `EXTENSA_FAST_LOAD=0` to disable both).

v1.0.0 serves one inference request at a time. Concurrent requests queue until the active request finishes.

### 3. Wire your coding agent

Both `serve` and `setup` default to 16,384 tokens. Match the server above by passing `--ctx 131072` to `setup`.

Extensa ships a built-in zero-dependency setup helper for **Pi**, **Oh My Pi (`omp`)**, **Claude Code**, **Codex CLI**, and **OpenCode** (previews changes by default; writes atomically with `0600` permissions on POSIX; refuses to overwrite conflicting entries unless `--force` is passed). For `omp`, it targets `~/.omp/agent/models.yml` (falling back to legacy `models.json` only when `models.yml` does not exist). JSON configs are parsed as strict JSON — JSONC comments (for example in `opencode.json`) are rejected cleanly without modifying the file:

```bash
# Use ./extensa instead of ./build/extensa when running from a prebuilt release archive.
./build/extensa setup --list
./build/extensa setup <pi|omp|claude-code|codex|opencode> --ctx 131072          # dry-run preview
./build/extensa setup <pi|omp|claude-code|codex|opencode> --ctx 131072 --apply  # apply (--check / --uninstall supported)
```

Or connect any OpenAI (`/v1`), Anthropic Messages or Gemini client directly (these client env vars satisfy SDK key checks; pass `--api-key-file PATH` to `extensa serve` if you want server-side authentication):

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8087" ANTHROPIC_API_KEY="local-extensa"
export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:8087" GEMINI_API_KEY="local-extensa"
export OPENAI_BASE_URL="http://127.0.0.1:8087/v1"  OPENAI_API_KEY="local-extensa"
```

## Benchmarks & Verification

Single-stream (`c=1`), single device: **NVIDIA RTX 5060 Laptop 8 GB (`sm_120a`, 115 W)**, Intel Core Ultra 7 255H, 32 GB DDR5, NVMe SSD. Extensa `v0.8.0` running `Qwen4-35B-A3B-NVFP4` + `DFlash2` + `--kv-mode int4`, all 8/8 routed experts active.

| Workload | `v0.8.0` Result | Details |
|---|---:|---|
| 6-prompt chat (`tools/suites/chat_6prompt.json`, `T=0.7`) | **200.6 tok/s** mean | `195.1` median · coding `197–225` · reasoning `292` (2-pass A/B/B/A) |
| Bundled suite (`tools/bench_suite.py`, `T=0.7`) | **191.2 tok/s** mean | creative `142–148` · tech `178–187` · coding `218–274` |
| 10.4K long-context (`tools/bench_suite.py`, `T=0.7`) | **162.4 tok/s** decode | **5,723 tok/s** cold prefill (`1.82 s`) |
| Greedy decode (`T=0.0`) | **286.1 tok/s** | **293.8 tok/s** greedy peak · `329 tok/s` 2-turn coding edits |
| Long-context retrieval (470K & 650K NIAH) | **155.9 tok/s** @ 470K | `3/3` needles at 470K & 650K (`--ctx 1048576`) · `236.5K tok/s` NVMe restore |
| Output fidelity (`tools/eval_kld.py`, 4K INT8 KV vs BF16 gold) | **KLD = 0.0237 <= 0.025** | `100%` top-5 |

**Verification & honest scope:**
Determinism applies specifically to `dump-logits` all-VRAM batched prefill. Hybrid layouts, decode and speculative verification can vary between runs.

- **Reproducible tools:** Run [`tools/bench_suite.py`](tools/bench_suite.py) (`--frozen-profile` for isolated runs) for end-to-end chat + 10.4K timings, [`tools/bench_ab.py`](tools/bench_ab.py) for interleaved `A/B/B/A` comparisons (supports `--dflash-a/-b` and `--extra-args-a/-b`), [`tools/eval_kld.py`](tools/eval_kld.py) (emits mean, `p95`, and `max`) against a raw BF16 dense gold reference (`EXTENSA_DENSE_BF16=1`), and [`tools/lora_eval_gate.py`](tools/lora_eval_gate.py) for LoRA release gating.
- **Prefill checks** in `./build/extensa-test` compare batched INT8 attention against FP64 and decode outputs and check fused hyper-connection (HC) kernels on supported GPUs. The [KLD release gate](docs/STABILITY.md#numerical-fidelity-gate) covers token-by-token decode.
- **Single-machine disclosure:** CI compiles Linux CUDA 12.8 `sm_89` and CUDA 13.1 `sm_120a` (plus the experimental Vulkan iGPU and standalone `--vulkan` targets), and runs CPU/loopback tests on Linux (including ASan/UBSan) and Windows (3 CUDA MSVC configs plus standalone `--vulkan`). There is no GPU CI runner yet — all GPU figures come from one laptop.

## How It Works

- **Three-tier memory hierarchy:** Packs dense layers, DFlash2, KV cache, and up to `3,411` hot MoE experts into `<7.6 GiB` VRAM; keeps all 10,240 experts in pinned host RAM (or `--expert-store mmap` on 16 GB hosts); and streams the 19.1 GiB per-layer embedding table directly from NVMe via `io_uring` (IOCP on Windows).
- **Concurrent GPU + CPU MoE decode:** Runs VRAM-resident experts on NVFP4 Tensor Cores while AVX2/AVX-VNNI CPU cores compute cold misses in parallel and fuse results back inline, with on-GPU sampling and verification keeping PCIe overhead minimal.
- **Lossless speculative decoding:** Pairs the NVFP4 DFlash2 drafter with an online suffix matcher and a lossless 2-branch `T>0` tree, accelerating coding and chat without distorting the target sampling distribution (`--spec-relaxed` is opt-in).
- **Elastic 1M context & zero-idle VRAM:** Demand-pages INT4/INT8 KV in 1K-token blocks (spilling cold pages to RAM and NVMe without sacrificing VRAM expert slots), caches shared prefixes on NVMe with zero active-turn SSD writes, and frees `100%` of VRAM on `--idle-sleep`.
- **Cross-generation NVIDIA & native OS support:** Runs from Pascal (`sm_61`) through Blackwell (`sm_120a`/`sm_121a`) on Linux and Windows MSVC, with streaming tool calls, JSON Schema grammar enforcement, and on-load dense LoRA merging (no persistent extra VRAM or decode overhead after merge).

<details>
<summary><strong>CLI reference, HTTP endpoints, environment knobs &amp; experimental backends</strong></summary>

### Subcommands & One-Shot Examples

```bash
./build/extensa generate ~/.local/share/extensa/base \
  --dflash ~/.local/share/extensa/dflash2 \
  --prompt "Write a C++20 lock-free ring buffer." --effort low --temp 0.0 --max-tokens 512

./build/extensa inspect ~/.local/share/extensa/base --ctx 16384
./build/extensa tokenize ~/.local/share/extensa/base --prompt "Hello"
./build/extensa dump-logits ~/.local/share/extensa/base --prompt-file prompt.txt --rows-from 0 --out out.f32
./build/extensa --version
./build/extensa-test              # full unit & GPU parity suite (--cpu-only for host-only)
```

### Core CLI Flags (`serve`, `generate`, `setup`)

| Flag | Default | Description |
|---|---|---|
| `--dflash <dir>` | none | Path to `RadixArk/Qwen4-35B-A3B-Dflash2` drafter checkpoint. A load failure warns and disables speculation |
| `--lora <dir>` / `--lora-scale <F>` | none / `1.0` | Merge a PEFT LoRA adapter on-load (no persistent extra VRAM or decode overhead after merge; transient staging is freed during load) |
| `--lora-allow-unapplied` | off | Skip unsupported routed-expert tensors and validate all remaining LoRA targets |
| `--ctx <N>` | `16384` | Maximum context length (elastic demand-paged KV + host/NVMe spill up to `1M`) |
| `--kv-mode auto\|int8\|int4` | `auto` | Auto-selects `int4` on `<= 10 GiB` VRAM at `--ctx >= 32768`, else `int8` |
| `--spec-window <N>` / `--spec-relaxed <TAU[/H]>` | `8` / off | Max DFlash2 verify window (suffix cache widens to `16`); opt-in non-exact relaxed accept |
| `--effort <level>` | `low` | Reasoning effort: `off\|none\|disabled`, `minimal\|low`, `medium\|high`, `xhigh\|max`, or `[0,1]` (Qwen4 folds to 4 levels) |
| `--expert-profile <PATH>` | XDG cache | Override warm expert profile path (default `$XDG_CACHE_HOME/extensa/warm-cache/<model>[_<lora>]-<hash>.bin`, legacy read fallback `<model_dir>/.extensa-warm-cache.bin`) |
| `--deterministic-promotions` | off | Opt-in synchronous expert promotions drain during `generate` (removes cache-timing races; does not guarantee bit-exact text across batched GPU reductions) |
| `--rows-from <N>` | `0` | Write logit rows `>= N` only in `dump-logits` (shrinks long-context dumps) |
| `--temp` / `--top-p` / `--top-k` / `--rep-penalty` / `--seed` | `0.0` (`0.7` serve) / `0.95` / `40` / `1.0` / `42` | On-GPU sampling and deterministic Philox4x32-10 RNG controls |
| `--json-object` / `--json-schema <PATH>` | off | Compiled PDA grammar enforcement with forced-token speculation (`generate`) |
| `--host` / `--port` / `--model-name` | `127.0.0.1` / `8087` / `qwen4-35b-a3b` | Server bind address, port, and advertised `/v1/models` ID (`serve`) |
| `--api-key-file <PATH>` / `--cors-origin <ORIGIN>` | none / off | Constant-time Bearer / `x-api-key` auth on `/v1/*` and `/metrics`; opt-in CORS |
| `--lazy-start` | off | Listen immediately and load on the first inference request |
| `--idle-sleep <SEC>` | `0` (off) | Release `100%` of VRAM after `SEC` idle seconds (retains host expert RAM by default for fast wake; `EXTENSA_SLEEP_RETAIN_RAM=0` frees host RAM while keeping the fast loader; `EXTENSA_FAST_LOAD=0` disables fast load too); auto-wake on request |
| `--sse-keepalive-ms <N>` | `15000` | SSE `: keepalive` comment period during cold load and streaming prefill (`0` disables, `serve`) |
| `--prefix-cache-disk-mib <N>` / `--prefix-cache-dir <PATH>` | auto (`2048` in `serve` if `>= 16 GiB` free) | Lazy page-deduped NVMe Radix Prefix Cache (`0` to disable; `$XDG_CACHE_HOME/extensa/prefix-cache`) |
| `--expert-store ram\|mmap` / `--expert-store-path <PATH>` | `ram` | Linux-only `mmap` fallback for 16 GB RAM hosts (`MADV_WILLNEED` prefetched) |
| `--vram-headroom <MiB>` / `--ple-cache-mb <N>` | `64` / auto | VRAM desktop reserve and in-RAM PLE row cache (1–256 MiB) |
| `--buffered-ple` / `--direct-ple` | auto | Force buffered or direct PLE reads for `load-test`, `generate` and `serve` |
| `setup <agent> [--dry-run\|--apply\|--check\|--uninstall]` | `--dry-run` | Wire `pi`, `omp`, `claude-code`, `codex`, or `opencode` (`--force`, `--url`, `--model`, `--provider`, `--api-key`, `--ctx`, `--config-path`) |

Qwen4 automatically uses buffered PLE reads with RAM-backed experts when the host has at least 48 GiB total RAM and 32 GiB available. The row cache defaults to 256 MiB under those conditions. With `--direct-ple`, mmap experts or less memory, it defaults to 64 MiB (8 MiB below 24 GiB total RAM). Use `--ple-cache-mb` to set the size independently.

### HTTP Endpoints (`extensa serve`)

- `POST /v1/chat/completions` — OpenAI Chat Completions (SSE streaming with prefill `: keepalive` comments, `<think>` separation, `reasoning_effort`, streaming `tool_calls`, forced `tool_choice`, `response_format` JSON / JSON Schema, exact SSE `stop` sequences).
- `POST /v1/responses` — OpenAI Responses API (used by Codex CLI).
- `POST /v1/messages` & `POST /v1/messages/count_tokens` — Anthropic Messages API (SSE event stream with prefill `: keepalive` comments, `thinking`, `output_config.effort`, streaming `tool_use` / `tool_result`, multimodal inputs, `x-api-key` auth).
- `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent` and `:countTokens` — Gemini content, inline images, function calls and JSON schemas. Use `?alt=sse` for SSE or omit it for a streamed JSON array. With authentication enabled, send `x-goog-api-key` or `?key=`.
- `GET /v1beta/models` and `GET /v1beta/models/{model}` — Gemini model discovery. Client model names are aliases for the single served model. Point Gemini CLI at the server root with `GOOGLE_GEMINI_BASE_URL` and select API key authentication. Set `thinkingConfig.includeThoughts` to receive thought parts. `thinkingLevel` overrides `thinkingBudget`. A budget of `-1` keeps the server default, `0` disables thinking, `1–1024` selects low effort, `1025–4096` medium, and larger budgets high. These are effort hints without a separate token cap. Qwen4’s chat template folds medium into high.
- `GET /v1/models` — Non-blocking model metadata plus `capabilities` (`version: 1`, `kv_vram_cap_pages`, `kv_page_tokens`; the two KV fields are `null` while asleep/unhealthy).
- `GET /metrics` — Live JSON telemetry (VRAM slots, hit rates, speculation stats, prefix-cache dedup, `capabilities`).
- `GET /health` · `GET /` — Non-blocking liveness and sleep-state probe.

### Key Environment Overrides & Experimental Backends

- Runtime tuning: `EXTENSA_CPU_THREADS`, `EXTENSA_DENSE_BF16=1` (gold KLD reference), `EXTENSA_VRAM_HEADROOM_MIB`, `EXTENSA_MAX_VRAM_SLOTS`, `EXTENSA_KV_NVME_SPILL`, `EXTENSA_PREFIX_CACHE_WRITE_MODE=lazy|eager`, `EXTENSA_IOURING_WORKERS`.
- **Experimental backends (OFF by default, opt-in at configure time, no CI hardware coverage):**
  - **Standalone Vulkan 1.3 (`configure.py --vulkan`, or `--vulkan-test-only`):** runs `qwen4_moe` without CUDA or a Vulkan SDK (dynamic `libvulkan` / `vulkan-1.dll` loading + embedded SPIR-V) on discrete Vulkan 1.3 GPUs with 32-lane compute subgroups, FP16, INT16/64, buffer device address, and host-visible coherent VRAM — targeting AMD RDNA 2/3 and cross-vendor Vulkan 1.3 cards (8 GB+ VRAM with host-RAM expert caching, DFlash2, vision, `lm_head` LoRA, disk system-prompt cache, `generate`, `serve`, `dump-logits`, `tokenize`, and `check`). Originally contributed by [@ulrikadam](https://github.com/ulrikadam) in [Perlia](https://github.com/ulrikadam/perlia) (Apache-2.0). Linux & Windows CI compile coverage only.
    ```bash
    python3 configure.py --vulkan      # on Windows, add --pcre2-dir <prefix>
    ninja                              # builds ./build/extensa and ./build/extensa-vulkan-test
    ./build/extensa check              # verify discrete Vulkan 1.3 device suitability
    ./build/extensa serve <model_dir> --dflash <dflash_dir>
    ```
  - Intel NPU Vision (`configure.py --enable-npu-vision`, `EXTENSA_NPU_VISION=1`): runs Qwen4 ViT via runtime-loaded `libopenvino_c.so` with `0 MiB` VRAM.
  - Vulkan iGPU MoE (`configure.py --enable-vk-igpu`, `EXTENSA_IGPU=1`): offloads a fraction of CPU MoE misses to an integrated GPU (`subgroupSize=32`); CI compile coverage only.

</details>

## Documentation & License

- [`docs/STABILITY.md`](docs/STABILITY.md) — frozen `v1.0.0` CLI, HTTP API, metrics, and fidelity contract
- [`docs/WINDOWS.md`](docs/WINDOWS.md) — native Windows (MSVC + Ninja + IOCP) build, run, and tuning guide
- [`docs/ENV.md`](docs/ENV.md) — full `EXTENSA_*` environment variable reference
- [`SECURITY.md`](SECURITY.md) — trust model, network exposure, and vulnerability reporting
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — build, test, and verification receipt requirements
- [`llms.txt`](llms.txt) — concise machine-readable onboarding guide for agents and tools
- [`AGENTS.md`](AGENTS.md) — architecture principles, build/test commands, and source map
- [`docs/HISTORY.md`](docs/HISTORY.md) — chronological milestone log and release receipts
- [`docs/SM61_DP4A_REPORT.md`](docs/SM61_DP4A_REPORT.md) — independent Pascal `sm_61` (GTX 1080) report

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for architectural acknowledgments.
