# Extensa

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![GPU](https://img.shields.io/badge/CUDA-sm__61%20%E2%86%92%20sm__120a%20%C2%B7%208%20GB%20VRAM-76b900)](configure.py)
[![Stack](https://img.shields.io/badge/C%2B%2B20%20%2B%20CUDA-Zero%20Python%20Runtime-f7a41d)](configure.py)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20NVFP4%20%2B%20DFlash2-8b5cf6)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)

### Run a 35B frontier model (36 GB of weights) at 133–166 tok/s decode and 3,388 tok/s cold prefill on an 8 GB laptop GPU, with up to 128K context.

[`Qwen4-35B-A3B`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) is over **4× larger** than the 8 GB of VRAM on a laptop RTX 5060: 16.9 GiB of MoE experts (even in NVFP4) plus a 19.1 GiB embedding table. Most inference engines either refuse to load it or crawl at around 10 tok/s while waiting on the CPU.

**Extensa** is a C++20 and CUDA inference engine built from scratch for everyday 8 GB+ consumer GPUs (from Pascal GTX 10-series `sm_61` through Blackwell RTX 50-series `sm_120a`), with no Python runtime and no weight conversion. Named after Descartes' *res extensa*, it coordinates your GPU, system RAM, CPU cores, and NVMe SSD as a single pipeline to run raw Hugging Face safetensors at interactive speed, complete with an OpenAI + Anthropic-compatible server, tool calling, structured JSON output, persistent NVMe prefix caching, and automatic idle sleep.

| **133–166 tok/s chat** | **3,388 tok/s cold prefill** | **128K+ context** | **0.018 KLD fidelity** |
| :---: | :---: | :---: | :---: |
| Everyday chat at `T=0.7` (up to 213 tok/s on code and JSON; 100–120 tok/s at 8K) | 8K cold prompt in `2.29–2.55s` (`100×+` vs `llama.cpp`; **52K tok/s** warm NVMe cache) | Demand-paged INT4/INT8 KV cache with persistent NVMe prefix reuse across restarts | Tighter than raw FP8 (`0.0016` median KLD, `100%` top-5), `0 MiB` VRAM when idle |

![extensa Qwen4-35B-A3B RTX 5060 Laptop 8 GB Benchmarks](assets/benchmark-5060.png)

---

## Built for Real Daily Use

Most high-speed LLM engines assume a 24–128 GB datacenter card. Extensa is engineered to live smoothly on the laptop or desktop you actually work on every day:

- **Zero Python runtime, zero repacking:** Builds with `ninja` into a single native C++20/CUDA binary (`build/extensa`) that reads raw Hugging Face `safetensors` shards directly on startup (with an optional `--portable` x86_64 AVX2 build and zero Vulkan SDK build dependency for opt-in iGPU offload).
- **10–13× faster than `llama.cpp` on the same 8 GB GPU:** Delivers **133–166 tok/s** in real interactive `T=0.7` chat (and **149–213 tok/s** on greedy code/JSON, **100–120 tok/s** at 8K context) at **128K context** on an 8 GB RTX 5060 Laptop — **10–13× faster** than full-quality `llama.cpp` (`10–15 tok/s`), **3× faster** than 2-bit `UD-IQ2_XXS` (`44–51 tok/s`), and **100×+ faster** on cold 8K prompt prefill (**`3,032–3,388 tok/s`**, `2.29–2.55s` vs `~30 tok/s`). Auto-scales across Pascal (`sm_61` GTX 1080/1070 via native `__dp4a` — see [SM61_DP4A_REPORT.md](docs/SM61_DP4A_REPORT.md)), Ampere/Ada (`sm_86`/`sm_89`), and 8–128 GB Blackwell GPUs (bulk-loading all `10,240` experts into VRAM on 24 GB+ cards with zero CPU misses!).
- **Gives 100% of your GPU back when idle:** Pass `--idle-sleep 300` and Extensa tears down its CUDA context (`0 MiB` VRAM via `cudaDeviceReset()`) and releases host expert RAM while `/health` stays responsive (`"sleeping": true`), transparently reloading on the next request via sequential shard streaming with per-shard page-cache eviction (zero swap storm on 32 GB laptops).
- **Elastic 128K+ context & Persistent NVMe Radix Prefix Cache:** Demand-paged INT4/INT8 KV pages (`--kv-mode int4` uses only 4 tail expert slots per 1K page) borrow VRAM slots only as your conversation grows, spill cold pages to pinned host RAM backed by a compact VRAM-resident pooled FP8-TC QSA indexer, and deduplicate multi-turn / system-prompt KV pages across branching chats in an SGLang-style **Radix Prefix Cache** (`1.5 GiB` unique RAM cap, with NVMe disk persistence via `--prefix-cache-disk-mib` restoring 8K prefixes in **`90 ms` = `52,248 tok/s`** across `--idle-sleep` and server restarts).
- **Drop-in OpenAI + Anthropic-compatible server + Streaming Tool Calling & Structured JSON Outputs:** Streaming SSE `/v1/chat/completions` and Anthropic Messages API `/v1/messages`, `<think>` reasoning separation, `reasoning_effort` / Anthropic `thinking` + `output_config.effort`, `developer` role, incremental streaming tool calls (`tools` / `tool_calls` / `tool_use` with schema-aware typing, token-level forced `tool_choice`, and `parallel_tool_calls: false` / `disable_parallel_tool_use`), exact SSE `stop` / `stop_sequences` filtering, OpenAI `response_format` (`json_object` & `json_schema`) with **0.00 ms grammar-forced speculation** (keeping `<think>` unconstrained), `Transfer-Encoding: chunked` + `Expect: 100-continue` + mid-prefill/decode client disconnect cancellation, live `/metrics` JSON telemetry, and constant-time `Authorization: Bearer` / `x-api-key` auth (`--api-key-file`).

---

## Benchmarks (RTX 5060 Laptop · 8 GB VRAM)

Measured on an **NVIDIA GeForce RTX 5060 Laptop GPU** (`sm_120a`, 115W, 7.62 GiB usable VRAM, 384 GB/s GDDR7) + **Intel Core Ultra 7 255H** (6P+8E AVX-VNNI, 32 GB DDR5) + NVMe SSD, running [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (**`--ctx 131072 --kv-mode int4`**; raw Hugging Face safetensors, zero conversion):

| Engine | Hardware | VRAM | Everyday Decode (`c=1`) | Cold 8K Prefill | Notes |
|---|---|---:|---:|---:|---|
| **Extensa (NVFP4 + Q6_32 + FP8/FP4-TC + DFlash2)** | **RTX 5060 Laptop** | **8 GB** | **133–166 tok/s** interactive<br>(`100–120` @ 8K · `149–213` code/JSON) | **3,032 – 3,388 tok/s**<br>(`2.29–2.55s` cold · `52K` disk cache) | **`0.018` KLD** (`0.0016` p50) · **128K ctx** · raw safetensors · `99/99` tests pass |
| `llama.cpp` (`UD-IQ2_XXS` 2-bit) | RTX 5060 Laptop | 8 GB | 44–51 tok/s | ~100–200 tok/s | Heavy 2-bit quantization loss, short context |
| `llama.cpp` (`Q4_K_XL` 4-bit hybrid) | RTX 5060 / 5060 Ti | 8–16 GB | 10–15 tok/s | 25–35 tok/s | Full 4-bit quality, bottlenecked by CPU MoE offload |
| `vLLM` / `SGLang` | Datacenter / 24 GB+ | 24–80 GB | 50–160 tok/s | fast | Multi-user serving engines; cannot load on 8–16 GB GPUs |

> **Honest everyday numbers & verified fidelity:** Measured live at `--ctx 131072 --kv-mode int4` on an 8 GB RTX 5060 Laptop: interactive `T=0.7` chat runs **133–166 tok/s** (`153.7–166.4` cool, `132.8–143.5` thermal-steady) via inclusive Sun et al. Block Verification + dynamic verify windows, 8K long-context decode runs **100–120 tok/s** (`111–120` greedy, up to `130 tok/s` CLI), verbatim code edits hit **198.8 tok/s** via `V=16` Suffix Automaton matching, and greedy code/JSON peaks at **181–213 tok/s**. Cold 8K prefill runs **`3,032–3,388 tok/s`** (`2.29–2.55s`, **55.4 TFLOPS** `N=128/K=128` W4A4 NVFP4 MoE + `cublasLt` FP8-E4M3 dense + 2Q sparse QSA FP8-TC), while repeat prefixes restore from the persistent NVMe Radix Prefix Cache in **`90 ms` (`52,248 tok/s`)**. Fidelity vs raw unquantized `BF16 + INT8_KV` is **`0.018` mean / `0.0016` median KL-divergence** (`100%` reference top-1 in top-5 on dense `1024+128`, **`0.0155`** mean / **`97.7%` top-1** on 3K sparse QSA prefill), with `99/99` unit & GPU/Vulkan parity tests passing and **0 MiB** VRAM when idle-sleeping. On Pascal **GTX 1080 8 GB (`sm_61`)**, Extensa's native `__dp4a` backend delivers **~75 tok/s** decode (`46 tok/s` @ 16K context) — see [SM61_DP4A_REPORT.md](docs/SM61_DP4A_REPORT.md).

---

## Quickstart

### Requirements
- **Linux x86_64** or **Windows 10/11 x64 (native MSVC + Ninja + IOCP)** with an **NVIDIA GPU** from **Blackwell (`sm_120a`: RTX 5060–5090 / PRO 5000, primary target)**, **Ada/Ampere (`sm_89`/`sm_86`: RTX 40xx/30xx)**, or **Pascal (`sm_61`: GTX 1080/1070 via native `__dp4a`, CUDA 12.x)** — auto-detected by `configure.py` (≥ 8 GB VRAM)
- **x86_64 CPU** with `AVX2` + `FMA` + `F16C` (AMD Ryzen & Intel Haswell+; `AVX-VNNI` auto-detected when available, zero-Port-5 interleaved non-VNNI AVX2 path on older CPUs; 32 GB+ system RAM recommended for 8–16 GB GPUs, or `--expert-store mmap` on 16 GB hosts)
- **Build tools (Linux):** CUDA Toolkit 13.0+ for Blackwell (12.x for `sm_61`/`sm_86`/`sm_89`), `g++` (C++20), `ninja`, `liburing`, `libpcre2`, and `python3` (only to generate `build.ninja`)
  - **Arch / Omarchy:** `sudo pacman -S ninja liburing pcre2`
  - **Ubuntu / Debian:** `sudo apt install ninja-build liburing-dev libpcre2-dev`
  - **Fedora:** `sudo dnf install ninja-build liburing-devel pcre2-devel`
- **Build tools (Windows):** Visual Studio 2022/2026 (`cl.exe` x64, works in PowerShell, Developer Prompt, or MSYS2/UCRT64), CUDA Toolkit 12.x/13.0+, `ninja`, `python3`, and `pcre2` (via `vcpkg install pcre2:x64-windows-static` or `pcre2:x64-windows`; CI-verified across `dynamic-md`, `static-mt`, and `pascal-sm61`)
- **Model weights (~46 GB NVMe total):**
  - Target (`~44 GB`): [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
  - Drafter (`~2 GB`, optional, strongly recommended): [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Filesystem tip:** Pass `--buffered-ple` if your filesystem does not support `O_DIRECT` (ZFS, overlayfs, tmpfs, or WSL2).

### 1. Build & Download Weights
```bash
git clone https://github.com/dialectmaterial/extensa.git
cd extensa

# Generate build.ninja and compile build/extensa + build/extensa-test
python3 configure.py --models=qwen4_moe
ninja

# Download raw Hugging Face safetensors (no conversion or repacking needed)
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir ~/.local/share/models/qwen4-35b-a3b-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/.local/share/models/qwen4-35b-a3b-dflash2
```

#### Windows (Native MSVC + Ninja + IOCP)
Open an **x64 Native Tools Command Prompt for VS 2022** (or run `vcvars64.bat`, or source MSVC + CUDA into an MSYS2/UCRT64 shell), install PCRE2 with `vcpkg`, and build natively:
```bat
:: Recommended: static MSVC runtime (/MT) + static PCRE2 (no pcre2-8.dll / vcruntime DLL dependency; works in PowerShell & MSYS2)
vcpkg install pcre2:x64-windows-static
python configure.py --models=qwen4_moe --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
ninja
build\extensa-test.exe

:: Or dynamic (/MD + pcre2-8.dll on PATH):
vcpkg install pcre2:x64-windows
python configure.py --models=qwen4_moe --pcre2-dir C:\vcpkg\installed\x64-windows
ninja
```
Windows uses native **IOCP overlapped async I/O** (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`, or `--buffered-ple`), **Winsock2** (`WSAPoll`), `CreateFileMappingA`/`MapViewOfFile`, `GetLogicalProcessorInformationEx` hybrid P+E core discovery, and dynamic `vulkan-1.dll` loading for opt-in Vulkan iGPU offload (`EXTENSA_IGPU=1`).

### 2. Start the OpenAI + Anthropic-Compatible Server
```bash
./build/extensa serve ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --host 127.0.0.1 --port 8087 \
  --ctx 131072 --idle-sleep 300 \
  --model-name extensa-qwen4
```

Point any OpenAI-compatible client (Open WebUI, Pi, OpenCode, `curl`, Python SDK) at `http://127.0.0.1:8087/v1`, any Anthropic Messages client (Claude Code, Anthropic SDKs) at `http://127.0.0.1:8087`, or inspect live engine telemetry at `GET http://127.0.0.1:8087/metrics`.

### 3. Or Run One-Shot CLI
```bash
# Greedy speculative generation
./build/extensa generate ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --prompt "Write a clean C++20 lock-free ring buffer." \
  --effort low --temp 0.0 --max-tokens 512

# Grammar-constrained JSON Schema output (0.00 ms forced schema-key drafting)
printf '{"type":"object","properties":{"name":{"type":"string"},"version":{"type":"string"}},"required":["name","version"]}\n' > schema.json
./build/extensa generate ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --prompt "Return name and version for Extensa." \
  --json-schema schema.json --effort off --temp 0.0

# Inspect model shards, VRAM budget, and expert slot allocation
./build/extensa inspect ~/.local/share/models/qwen4-35b-a3b-nvfp4 --ctx 16384

# Run unit & GPU/Vulkan kernel parity tests (99/99)
./build/extensa-test
```

---

## How It Works

1. **Three-Tier Memory Hierarchy (VRAM + 2 MiB THP Pinned RAM + NVMe `io_uring`)**
   - **VRAM (`< 7.6 GiB`):** Holds all dense layers, `lm_head`, DFlash2 drafter (`Q6_32` + NVFP4 4/6), recurrent states, elastic INT8 KV, and **3,184 hot MoE experts** (at `--ctx 131072` with `V=16`!) via deferred cache sizing (`--vram-headroom 64`), borrowed prefill scratch/cuBLAS workspace, pre-warmed `.extensa-warm-cache.bin`, prompt-seeded warm-start, O(log N) indexed binary min-heap LRFU eviction, and idle-DDR5 round-boundary promotion bursts.
   - **2 MiB THP Pinned Host RAM (`~16.9 GiB`):** Maps all 10,240 NVFP4 routed experts (`posix_memalign` + `madvise` THP + `cudaHostRegister`) + DFlash2's GPU-mapped rank-256 selector codebooks + cold KV overflow pages + deduplicated **Radix Prefix Cache** (`1.5 GiB` unique RAM cap). On `--idle-sleep` wake, streams expert shards sequentially and evicts OS page cache per shard to prevent swap storms.
   - **NVMe SSD (`19.1 GiB`):** Streams the FP8 Per-Layer Embedding (PLE) n-gram table (supporting both F32 & BF16 `weight_scale` checkpoints) via `io_uring O_DIRECT` overlapped inside Layer 0, fronted by an 8 MiB in-RAM direct-mapped PLE cache.
2. **Sector-Aligned `Q6_32` Dense & Output Head + Fused On-GPU Sampling & Block Verification**
   - Quantizes GDN, QSA, PLE, `hc.down`, and `lm_head` on-load from BF16 into sector-aligned `Q6Block1024` (`6.25 bpw`, `1.5×` lower quantization error than row-scaled FP8) — freeing **+246 extra VRAM expert slots** while hitting **358 GB/s** L2-assisted effective bandwidth on `lm_head` (`1.14 ms/r` including zero-loop 16-rows/CTA fused argmax that eliminates 7.95 MB FP32 logits writes/reads on greedy verify), paired with raw-logit `apply_repetition_penalty_batch`, 64-tile warp-bitonic `topk_batch_f32` (`<= 4 KB` D2H), rollback-safe `__host__ __device__` `Philox4x32-10` RNG, and GPU **Sun et al. Block Verification** (`96 B` D2H).
3. **DFlash2 + Dual-Branch Tree Speculation, O(1) Suffix Automaton (`V=16`) & JSON Schema Grammar**
   - Runs `RadixArk/Qwen4-35B-A3B-Dflash2` (fused `Gate+Up+SwiGLU`, SWA Split-KV=2, dynamic 512-token supplement, and GPU deterministic/stochastic rank-256 selectors inside cached `cudaGraphExec_t`, `1.72 ms/r`) fed by **layer `L+1`'s learned Hyper-Connection mixed attention inputs**.
   - Pairs DFlash2 with **Dual-Branch Tree Speculation** (`EXTENSA_TREE_SPEC`, verifying primary + runner-up/SAM Branch B in the same batched pass with automatic Branch-B KV compaction), a zero-VRAM **O(1) Online Suffix Automaton (SAM)** over up to 256K tokens widening the verify window to `V=16` on verbatim matches (`198.8 tok/s` on code edits), and a compiled **JSON / JSON-Schema Pushdown Automaton** that injects deterministic schema tokens at `0.00 ms` draft cost while keeping `<think>...</think>` reasoning unconstrained.
4. **ReplaySSM Immutable FP32 Gated DeltaNet & Immutable Conv/PLE Replay**
   - Verifies all 30 GDN layers in registers via 4-CTA/head kernels against immutable FP32 state, conv buffers, and PLE ring history up to `V=16`, committing only the accepted prefix (`0.00e+00` FP32 parity) — eliminating verification snapshot buffers and redundant D2D copies.
5. **Dual-Bus Hybrid MoE (CUDA + AVX-VNNI/AVX2 + Opt-In Vulkan iGPU) & 3,388 tok/s Blackwell FP8+FP4 Prefill**
   - **Decode:** 40 KB device `expert_to_slot` mirror + 1-CTA `moe_plan_route_batch` launches indirect Blackwell FP16 Tensor Core grouped NVFP4 GPU hits immediately behind `shared_expert` (zero host sync, with Blackwell Programmatic Dependent Launch and selective multi-token PCIe miss-splitting + promote-in-place for `cnt >= 4` misses), overlapped concurrently with a sysfs P+E topology-aware (excluding LP-E) **AVX-VNNI / zero-Port-5 AVX2** CPU miss tier on zero-cliff partial 2 MiB THP pinned memory (`64 B` cache-line padded atomics, single-barrier fused `x_quant` + Gate/Up/SiLU + Down). Optionally split misses onto an integrated GPU via zero-copy **Vulkan (`EXTENSA_IGPU=1`, requiring `subgroupSize=32`)** sharing the same DDR5 pages (`VK_EXT_external_memory_host` + `VK_KHR_buffer_device_address`, runtime `dlopen` of `libvulkan.so.1`). On Pascal (`sm_61`), routes cleanly through dedicated `src/ops/gemv_sm61.cu` `__dp4a` kernels.
   - **Prefill:** Dynamic up-to-16K mega-batch borrows tail expert slots to run **`cublasLt` FP8-E4M3 Tensor Core** dense projections (reusing `Q6_32`/`MXFP8`/`FP8` weights without changing decode precision), L2-fused HC (`gr_rmsnorm_fp8_inject`, 34 → 14 MiB) and L2-compact BF16/FP8 Chunk-64 Schur-complement WY GDN (31 → 19 MiB), **2-query/CTA exact sorted-union sparse QSA FP8-TC** (0-bank-conflict SMEM, 3 CTAs/SM), async overlapped deduplicated PLE `io_uring` fetch (64 MiB default PLE cache), and **55.4 TFLOPS `BM=64/128, BN=128, BK=128` 2/3-stage `cp.async` W4A4 NVFP4 grouped MoE** (`cnt >= 8`) with fused SwiGLU+NVFP4 quantize and PCIe-hiding wave ordering (**`3,032–3,388 tok/s`** cold 8K prefill in `2.29–2.55s`, restoring hot slots in `10–52 ms`).
6. **Elastic Demand-Paged INT4/INT8 KV, VRAM Pooled FP8-TC Indexer & Persistent NVMe Radix Prefix Cache**
   - Allocates exact-parity INT8 KV (`11.56 MiB` = 7 slots/1K page) or Sign-Magnitude Group-32 INT4 KV (`--kv-mode int4`, **4 slots/1K page**, `15.2 KB` SMEM 4 CTAs/SM 6-split decode) in **1,024-token pages** on demand (`0 MiB` static KV reservation), keeps the first 2K attention-sink pages + most recent pages hot in GDDR7 while spilling cold middle pages to GPU-mapped pinned host RAM backed by a compact **VRAM-resident pooled FP8-TC QSA indexer**.
   - Stores shared system/developer and multi-turn chat prefixes in an SGLang-style **Radix Prefix Cache** that deduplicates completed 1,024-token KV pages across sibling/child branches via `shared_ptr` and evicts stale LRU leaves first (`1.5 GiB` unique RAM cap). With `--prefix-cache-disk-mib <N>`, checkpoints `>= 2,048` tokens are persisted atomically to NVMe (`--prefix-cache-dir`, default `$XDG_CACHE_HOME/extensa/prefix-cache`) with checksum/fingerprint/KV-mode validation, LRU eviction, and a `>= 4 GiB` free-space guard — restoring 8K prefixes in **`90 ms` (`52,248 tok/s`)** across `--idle-sleep` or server restarts.

---

## Configuration & CLI Reference

<details>
<summary><strong>Click to expand CLI flags, environment overrides & HTTP endpoints</strong></summary>

### Subcommands
- `extensa inspect      <model_dir> [--ctx N]` — Print tensor inventory, VRAM budget, and expert cache slot count
- `extensa tokenize     <model_dir> (--prompt TEXT | --prompt-file PATH) [--effort xhigh|high|low|off]` — Inspect exact BPE + chat-template token IDs
- `extensa load-test    <model_dir> [--ctx N] [--buffered-ple]` — Benchmark cold load & warm-cache hydration
- `extensa generate     <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) [options]` — One-shot CLI generation
- `extensa dump-logits  <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) --out FILE.f32 [--ctx N]` — Dump per-token FP32 logits (combine with `EXTENSA_DENSE_BF16=1` for KLD scoring)
- `extensa serve        <model_dir> [options]` — OpenAI + Anthropic-compatible HTTP/SSE server

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--dflash <dir>` | none | Path to `RadixArk/Qwen4-35B-A3B-Dflash2` drafter checkpoint |
| `--lora <dir>` / `--lora-scale <F>` | none / `1.0` | Merge a Hugging Face PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`, e.g. `Qwen4-35B-A3B-omp-v3-lora`) on-load into dense BF16 weights before quantization (`0 B` extra VRAM, `0%` decode overhead; `qwen4_moe`) |
| `--spec-window <N>` | `8` | Maximum DFlash2 speculative verification window (SAM `match_len >= 8` widens up to `V=16`) |
| `--ctx <N>` | `16384` | Maximum context length (elastic demand-paged INT8/INT4 KV + host spill up to `128K+`) |
| `--kv-mode int8\|int4` | `int8` | QSA KV cache format (`int8` = 7 expert slots/1K page; `int4` = sign-magnitude Group-32 INT4 KV at 4 slots/1K page with FP8-TC compressed QSA indexer; `qwen4_moe`) |
| `--vram-headroom <MiB>` | `64` | Free VRAM headroom reserved for desktop/compositor before sizing the expert cache |
| `--ple-cache-mb <N>` | `64` | Direct-mapped in-RAM PLE row cache size in MiB (`1–256`, rounded down to a power of 2) |
| `--effort <level>` | `low` | Qwen4 reasoning effort: `off` \| `low` \| `high` \| `xhigh` |
| `--temp <F>` / `--top-p <F>` / `--top-k <N>` | `0.0` (`0.7` in `serve`) / `0.95` / `40` | Sampling parameters (`0.0` = exact greedy) |
| `--rep-penalty <F>` / `--seed <N>` | `1.0` / `42` | On-GPU raw-logit repetition penalty & deterministic Philox4x32-10 RNG seed (`generate`; random per request in `serve` when omitted) |
| `--prompt-file` / `--prompt-ids-file` | none | Load raw/chat prompt from file or pre-tokenized comma/space-separated token IDs (`generate`, `dump-logits`) |
| `--max-tokens <N>` | `128` | Maximum generated tokens (`generate`) |
| `--json-object` / `--json-schema <PATH>` | off | Enforce valid JSON object or OpenAI JSON Schema via compiled PDA with `0.00 ms` forced-token speculation (`generate`) |
| `--host` / `--port` | `127.0.0.1` / `8087` | Bind address and TCP port (`serve`) |
| `--model-name <ID>` | `qwen4-35b-a3b` | Model ID advertised by `/v1/models` |
| `--api-key-file <PATH>` | none | Constant-time `Authorization: Bearer <key>` or `x-api-key: <key>` auth on `/v1/*` and `/metrics` (`/health` stays open) |
| `--idle-sleep <SEC>` | `0` (off) | Release 100% of VRAM & host experts after `SEC` idle seconds; auto-wake on next request |
| `--prefix-cache-disk-mib <N>` | `0` (off) | Opt-in NVMe disk budget in MiB for persisting `>= 2,048`-token Radix Prefix Cache checkpoints across `--idle-sleep` and server restarts (e.g. `2048`–`8192`; LRU eviction, always leaves `>= 4 GiB` free disk space; `qwen4_moe`) |
| `--prefix-cache-dir <PATH>` | `$XDG_CACHE_HOME/extensa/prefix-cache` | Directory for persistent Radix Prefix Cache checkpoints when `--prefix-cache-disk-mib > 0` (falls back to `~/.cache/extensa/prefix-cache`) |
| `--expert-profile <PATH>` | `<model_dir>/.extensa-warm-cache.bin` | Pre-warmed `40×256` hot-expert profile path |
| `--buffered-ple` | off (`O_DIRECT`) | Use buffered page-cache I/O instead of `O_DIRECT` for the NVMe PLE table |
| `--expert-store ram\|mmap` | `ram` | `mmap` is an opt-in fallback for hosts with less RAM than the 16.9 GiB expert arena: experts are packed once into a derived, deletable 16.9 GiB cache file and mapped read-only, so the page cache backs them instead of swap. Needs that much free disk. Linux only for now (rejected on Windows); the default `ram` path is unchanged |
| `--expert-store-path <PATH>` | `<model_dir>/.extensa-expert-store.bin` | Expert store location (falls back to `$XDG_CACHE_HOME/extensa/` when `<model_dir>` is read-only) |
| `--raw` / `--profile` | off | Skip chat template framing / print per-component & 40-layer GPU/CPU join latency buckets (`generate`) |

### Environment Overrides
- `EXTENSA_CPU_THREADS` — Override AVX2/AVX-VNNI CPU MoE worker thread count (default: auto physical-core discovery — hybrid Intel P+E excluding LP-E, or 1 thread per physical core on non-hybrid SMT CPUs via sysfs `thread_siblings_list`, capped at 16; explicit override allowed up to `hardware_concurrency`)
- `EXTENSA_IOURING_TIMEOUT_MS` — Override `io_uring` CQE wait timeout in milliseconds before falling back to `pread()` (default `10000` ms)
- `EXTENSA_PLE_CACHE_MB` — Override default in-RAM PLE row cache size in MiB (`1–256`, rounded down to a power of 2; overridden by `--ple-cache-mb`)
- `EXTENSA_VRAM_HEADROOM_MIB` — Override `--vram-headroom` (`16–1024` MiB, default `64`)
- `EXTENSA_VRAM_KV_PAGES` — Override maximum resident hot VRAM KV page count before spilling cold pages to pinned RAM
- `EXTENSA_MAX_VRAM_SLOTS` — Cap allocated VRAM expert cache slots (useful for simulating smaller GPUs)
- `EXTENSA_TREE_SPEC` — Set to `0` to disable Dual-Branch Tree Speculation (default: `1`)
- `EXTENSA_BLOCK_VERIFY` — Set to `0` to disable Sun et al. Block Verification on stochastic decoding (default: `1`)
- `EXTENSA_STOCH_DRAFT` / `EXTENSA_DRAFT_T_MULT` — Control stochastic DFlash2 drafting and draft temperature multiplier
- `EXTENSA_DRAFT_VOCAB` — Override DFlash2 draft head shortlist size (`32768`, `81920`, or `0` for full 248K)
- `EXTENSA_CPU_SELECTOR` — Set to `1` to force CPU rank-256 DFlash2 candidate selector instead of GPU-mapped selector
- `EXTENSA_GPU_PREFILL_MIN` — Minimum prompt token count to activate layerwise PCIe streaming GPU prefill (default `96`)
- `EXTENSA_PREFILL_FP8_TC` / `EXTENSA_PREFILL_FP8_FAST_ACCUM` — Toggle Blackwell `cublasLt` FP8-E4M3 dense prefill (default `1`; auto-disabled under `EXTENSA_DENSE_BF16=1`)
- `EXTENSA_PREFILL_FP4_TC` / `EXTENSA_PREFILL_FP4_TC_N128` / `EXTENSA_PREFILL_CPU_SHARE` — Control Blackwell W4A4 NVFP4 prefill MoE (`N=128/K=128` default `1`) and hybrid CPU prefill offload share on unpinned layers
- `EXTENSA_IGPU` / `EXTENSA_IGPU_FRAC` / `EXTENSA_IGPU_MIN_U` — Opt-in zero-copy Vulkan integrated GPU MoE co-processor (`EXTENSA_IGPU=1`, default fraction `0.45` or `1.0` for low-CPU-load mode, minimum unique misses `8`)
- `EXTENSA_DENSE_BF16` — Set to `1` to keep dense weights in raw BF16 for reference KLD measurement
- `EXTENSA_DISABLE_THP_PIN` — Set to `1` to disable 2 MiB THP pinned host arena registration
- `EXTENSA_EXPERT_STORE` / `EXTENSA_EXPERT_STORE_PATH` — Same as `--expert-store` / `--expert-store-path` (the flags win)
- `EXTENSA_EXPERT_STORE_MADV` — `madvise` hint for the mapped expert store: `random` (default), `normal` or `sequential`
- `EXTENSA_PREFIX_CACHE_DISK_MIB` / `EXTENSA_PREFIX_CACHE_DIR` — Same as `--prefix-cache-disk-mib` / `--prefix-cache-dir` (CLI flags win)

### HTTP Endpoints
- `POST /v1/chat/completions` — OpenAI chat completions (SSE streaming, `<think>` separation, `reasoning_effort`, `developer` role, incremental streaming `tools` / `tool_calls` & `tool` messages, token-level forced `tool_choice` (`none` / `auto` / `required` / named function) + `parallel_tool_calls`, exact SSE `stop` sequences, `seed`, `repetition_penalty`, `stream_options.include_usage`, `response_format`: `json_object` / `json_schema`)
- `POST /v1/messages` — Anthropic Messages API (SSE `message_start` / `content_block_*` / `message_delta` / `message_stop` & non-streaming JSON, `system` string/blocks, `thinking` + `output_config.effort`, incremental streaming `tool_use` / `tool_result`, `tool_choice` (`auto` / `none` / `any` / `tool`) + `disable_parallel_tool_use`, `stop_sequences`, `x-api-key` auth, Anthropic-formatted JSON errors)
- `GET /v1/models` — Active model metadata (non-blocking fast path)
- `GET /metrics` — Live JSON telemetry: active expert slots, overall & decode-only expert hit rates, speculative acceptance / Branch B wins / grammar-forced tokens, and Radix Prefix Cache deduplication stats
- `GET /health` · `GET /` — Non-blocking health & sleep-state probe (never blocks during prefill, generation, or sleep)
- **HTTP/1.1 transport:** Supports `Content-Length` and RFC 9112 `Transfer-Encoding: chunked` request bodies (32 MiB limit with `413 Payload Too Large`), `Expect: 100-continue`, CORS headers (`Authorization`, `x-api-key`, `anthropic-version`, `anthropic-beta`), and instant client-disconnect cancellation across queued sockets, prefill chunks, and decode.

</details>

---

## Project Layout

```text
extensa/
├── configure.py                 # Generates build.ninja (--models, --cuda-arch, --cuda-path, --static, --portable, --lto, --debug)
├── docs/                        # Architecture & performance notes (SM61_DP4A_REPORT.md, PHASE8_SUB1800_PREFILL.md)
├── include/extensa/ & src/
│   ├── core/                    # TigerStyle asserts, zero-dep JSON, safetensors, 2 MiB THP/VRAM arenas, NVMe Radix Prefix Cache, io_uring/IOCP PLE
│   ├── ops/                     # Modular CUDA kernels (gemm.cu, gemv_{fp8_bf16,moe_nvfp4,q6,sm61}.cu), AVX-VNNI/AVX2 CPU MoE & Vulkan iGPU shaders
│   ├── tokenizer/               # Native tiktoken.model BPE + PCRE2-JIT pretokenizer + chat framing
│   ├── server/                  # Non-blocking OpenAI + Anthropic HTTP/SSE server, incremental streaming tool calling, forced tool_choice, JSON Schema PDA grammar, exact SSE stop filter, /metrics & idle-sleep
│   └── models/qwen4_moe/        # Modular engine (engine_{init,cache,decode,prefill}.cpp, ops_{hc_ple,gdn,qsa}.cu, dflash2, lora, vision) + inkling2_mini
└── tests/                       # Modular C++20/CUDA/Vulkan unit & parity suite (test_{core_server,qwen4_kernels,qwen4_phases,inkling2}.cpp, 99/99)
```

---

## Development History (Phases 1–16)

<details>
<summary><strong>Click to expand verified milestone log</strong></summary>

- **Phase 1 — Core, Tokenizer & Raw Loader:** 36/36 golden Qwen4 tokenizer parity, 11-shard raw safetensors loader, FP8 dense packing, NVFP4 expert arena, `io_uring O_DIRECT` PLE store.
- **Phase 2 — Exact Forward Pass & SSE Server:** ~35.5 tok/s baseline on RTX 5060 Laptop (8 GB), OpenAI `/v1/chat/completions` SSE streaming with `<think>` separation.
- **Phase 3 — Blackwell Kernels, Dual-Bus MoE & INT8 KV:** 53–63 tok/s single-token decode via `sm_120a` `cvt.rn.f16x2.e2m1x2`, AVX-VNNI CPU miss tier, lossless INT8 KV + FP32 QSA sparse indexer, 110–158 tok/s prefill.
- **Phase 4 — DFlash2 Speculative Decoding:** Native `RadixArk/Qwen4-35B-A3B-Dflash2` drafter, batched Blackwell FP16 Tensor Core verify, register-resident GDN window.
- **Phase 5 — Production Server & Idle-Sleep:** `0 MiB` VRAM `--idle-sleep`, constant-time Bearer auth, `reasoning_effort` normalization, systemd integration.
- **Phase 6 — Kernel Fusion, DFlash2 CUDA Graph & Warm Cache:** 110–127 tok/s (`27.5–30.1 ms/r`), Four-over-Six NVFP4 DFlash2 in a single `cudaGraphExec_t`, Aging LRFU warm-cache profile, 12-core spin fix.
- **Phase 7 — Sector-Aligned `Q6_32`, Mixed HC Taps, ReplaySSM, Bias-12 VNNI & Streaming Prefill:** **163.1 tok/s mean** (`195` JSON/GSM8K, `164–184` Python, `137` C++20, `125–134` Prose @ `21.4–22.9 ms/r`), `2,982/10,240` expert slots, **`1,316 tok/s`** prefill up to 12K context.
- **Phase 8 — Elastic Demand-Paged KV, Host-Paged Cold Spill & Multi-Chat Snapshots:** Bit-exact (`0.00e+00` parity) 1,024-token demand-paged INT8 KV borrowing tail expert slots (`3,074/10,240` slots at 128K ctx), pinned host-RAM cold KV spill up to 128K+, and `1.5 GiB` LRU multi-chat prefix snapshots.
- **Phase 9 — Dynamic Draft Supplement, 16-Warp GPU Selector, O(1) Full-History N-gram, Criticality-Weighted LRFU & GPU Top-K Sampling:** **`172.7 tok/s` 5-workload mean at 128K context** (**213.0** JSON, **205.3** Python, **171.5** GSM8K, **139.5** Prose, **134.1** C++20), **118–128 tok/s** sampled chat (`T=0.7`) via 64-tile warp-bitonic GPU `topk_batch_f32` (`<= 4 KB` D2H), 64-tile `argmax_batch_f32`, 1-warp order-key router, BF16+F32 PLE `weight_scale`.
- **Phase 10 — 128K Radix Sparse Indexer, Zero-Barrier 4-Head Split-KV & 1,845 tok/s Streaming Prefill:** Multi-CTA tiled scoring + 4-pass 8-bit radix compaction (`3.65 ms/10L` at 128K, `2,047/2,047` bit-exact cells), zero-barrier 4-head register-shared Split-KV attention for QSA & DFlash2, dequant-once dense cuBLAS GEMMs, deduplicated batched PLE, `N=32` prefill grouped NVFP4 TC MoE, and 6-buffer cross-layer PCIe prefetch (`21.7 GB/s` effective, **`1,706–1,845 tok/s`** prefill at 8K–15.6K).
- **Phase 11 — Complete On-GPU Sampling, Exact HF RoPE Table, Batched Verify PLE & Official 8K Basalt Receipts:** On-GPU sequential-equivalent `apply_repetition_penalty_batch` (eliminating 8 MB logits D2H even with `rep_penalty != 1.0`), deterministic rollback-safe `Philox4x32-10` RNG (`--seed`), FP64-derived `__constant__` QSA RoPE `inv_freq` table, single-launch batched embed + Layer 1 PLE with inline verify snapshots, `--prompt-file` / `--prompt-ids-file`, **`108.7 tok/s` on exact 8K Basalt `code.ids`** (beating 16 GB 5060 Ti's `107.3 tok/s`), `33/33` unit tests PASS.
- **Phase 12 — RTX 5060 UX Hardening & Stages 1–6 Frontier Optimization:** Exact SSE stop-sequence filter, zero-swap-storm sequential shard wake, 40-layer GPU/CPU join profiler, GPU stochastic bilinear selector + Sun et al. Block Verification (`+13.5%` tok/s at `rep_penalty=1.12`), DFlash2 fused `Gate+Up+SwiGLU` / SWA Split-KV=2 (`1.72 ms/r`), 4-CTA GDN, QSA Split-KV=2, zero-loop fused `lm_head` argmax, VRAM reclamation (`+118` slots → `3,184/10,240` with `V=16`), O(log N) indexed binary min-heap + prompt-seeded warm-start (`+11.1%` cold-start 8K), 2 MiB THP + 8-group AVX2 CPU MoE + 1-CTA device `moe_plan`, O(1) Online Suffix Automaton (`V=16`, `198.8 tok/s` on verbatim code edits), and VRAM-resident QSA pooled index (`+24.8%` faster 51.6K spilled-KV prefill).
- **Phase 13 — Branching Tree Speculation, Radix Prefix Cache, JSON Schema Grammar, `/metrics` & Opt-In Vulkan iGPU MoE:** Dual-Branch Tree Speculation across GDN/PLE/QSA with Branch-B KV compaction, SGLang-style deduplicated Radix Prefix Cache (`shared_ptr` 1K KV pages, leaf-LRU eviction), compiled JSON / JSON-Schema PDA with `0.00 ms` forced-token speculation (OpenAI `response_format` + `--json-object`/`--json-schema`), `GET /metrics` telemetry, and runtime-loaded zero-copy Vulkan iGPU NVFP4 MoE co-processor (`EXTENSA_IGPU=1`); `52/52` unit tests PASS.
- **Phase 14 — On-Load LoRA, MXFP8 Shared Experts, Chunk-64 WY GDN, INT4 KV & Persistent NVMe Prefix Cache:** Zero-overhead on-load PEFT LoRA merging (`--lora`), Block-32 MXFP8 shared experts, Chunk-64 Schur-complement WY GDN prefill + 2D conv1d, Sign-Magnitude Group-32 INT4 KV (`--kv-mode int4`, 4 expert slots/1K page) + FP8-TC QSA indexer, and atomic NVMe disk persistence for the Radix Prefix Cache (`--prefix-cache-disk-mib`, **`90 ms` = `52,248 tok/s`** warm restore across restarts & `--idle-sleep`).
- **Phase 15 — Decode Kernel Floor, Blackwell PDL, Selective PCIe Miss-Splitting & Windows Hardening:** 15.2 KB SMEM 4-CTA/SM 6-split INT4 QSA decode (`1.73×`), FP8-TC indexer (`2.61×`), 40K+1K DFlash2 shortlist & Blackwell PDL, confidence-gated dynamic verify window + inclusive stochastic gate + zero-cliff partial 2 MiB THP slab pinning, selective multi-token decode PCIe miss-splitting (`cnt >= 4`) & promote-in-place (`decode_hit 68.7% → 78.0%`, `133–166 tok/s` interactive `T=0.7`), plus Windows native static `/MT` (`--static`), MSYS2 path normalization, and Intel Iris Xe Vulkan `requiredSubgroupSize = 32` fixes.
- **Phase 16 — Modular Split, Pascal `sm_61` dp4a Backend (PR #7) & 3,388 tok/s Cold 8K Prefill:** Split monolithic `gemv.cu`/`ops.cu`/`engine.cpp`/`test_phase1.cpp` into focused modules; integrated KGoldenboy's Pascal `sm_61` `__dp4a` & FP32-prefill backend (`src/ops/gemv_sm61.cu` + permanent CUDA 12.8 `pascal-sm61` Windows CI job); and cut cold 8K prefill from `4.61s (1,822 tok/s)` to **`2.29–2.55s (3,032–3,388 tok/s, +83%)`** via dynamic 16K mega-batch, Blackwell `cublasLt` FP8-E4M3 dense prefill, async overlapped PLE `io_uring`, **55.4 TFLOPS** `N=128/K=128` 2/3-stage `cp.async` W4A4 NVFP4 grouped MoE with PCIe-hiding wave ordering, 2Q/CTA exact sorted-union sparse QSA FP8-TC, and L2-fused HC/GDN (`0.018` dense / `0.0155` sparse KLD, `99/99` tests PASS). See [docs/PHASE8_SUB1800_PREFILL.md](docs/PHASE8_SUB1800_PREFILL.md) for the next `< 1.8s` cold prefill roadmap.

</details>

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for architectural acknowledgments (`squid5060`, Basalt/Strata, FlashInfer/NVIDIA Model Optimizer, Google Research TurboQuant, and RadixArk/Qwen).
