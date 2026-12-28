# Running Extensa on Windows

Extensa builds and runs **natively on Windows 10/11 (x64)** using MSVC, NVCC, Ninja, and native Windows IOCP async I/O. Windows and Linux share the same C++20/CUDA engine and get every update together — prebuilt archives on [Releases](https://github.com/dialectmaterial/extensa/releases/latest) are Linux-only for now, so Windows users build from source.

> **Avoid WSL2 for inference.** Running the Linux binary inside WSL2 adds paravirtualized CUDA/WDDM overhead and much higher disk latency (especially across `/mnt/c`, where `O_DIRECT` is unavailable), which heavily throttles the 19.1 GiB per-layer embedding (PLE) stream and CPU↔GPU MoE overlap. Build natively on Windows instead.

## Requirements

- **GPU:** NVIDIA GPU with `>= 8 GB` VRAM (`sm_61` Pascal through `sm_120a`/`sm_121a` Blackwell).
  - **RTX 50 series (`sm_120a`):** CUDA Toolkit **13.0+** (13.1 recommended) and driver **580+**.
  - **RTX 40 and older (`sm_61`–`sm_89`):** CUDA Toolkit **12.8+** and driver **570+** (or matching 12.x driver).
  - **Pascal (`sm_61`, GTX 10 series):** use CUDA Toolkit **12.x**; CUDA 13 can no longer compile for Pascal. Pass `--cuda-path` to `configure.py` if it picks another toolkit.
- **CPU & RAM:** x86_64 CPU with `AVX2` + `FMA` + `F16C`. **32 GB RAM** is recommended for 8–16 GB GPUs (`--expert-store mmap` is Linux-only).
- **Storage:** ~55 GB free on a **local NTFS NVMe SSD** (avoid HDDs, external USB drives, or network mounts — PLE rows stream from disk).
- **Build tools:**
  - **Visual Studio 2022** (or Build Tools for VS 2022) with the **Desktop development with C++** workload. *(Note: CUDA 12.8's `cudafe++` fails against VS 2026 / MSVC 14.52 STL headers — use VS 2022.)*
  - **Python 3** (used only by `configure.py`, never at runtime).
  - **Ninja** (`winget install Ninja-build.Ninja` or `choco install ninja`).
  - **vcpkg** for PCRE2 (`git clone https://github.com/microsoft/vcpkg C:\vcpkg && C:\vcpkg\bootstrap-vcpkg.bat`).

## 1. Build from source

Open an **x64 Native Tools Command Prompt for VS 2022** (from the Start Menu) and run:

```bat
C:\vcpkg\vcpkg.exe install pcre2:x64-windows-static

git clone https://github.com/dialectmaterial/extensa.git
cd extensa
python configure.py --models=qwen4_moe --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
ninja
```

`configure.py` auto-detects your installed CUDA Toolkit and GPU compute capability via `nvidia-smi`. If detection fails or you want to target a specific architecture, pass `--cuda-arch` and/or `--cuda-path` explicitly (for example `--cuda-arch=120a` for RTX 50 series or `--cuda-arch=89` for RTX 40 series).

For a dynamic `/MD` build instead of static `/MT`, install `pcre2:x64-windows`, omit `--static`, and keep `C:\vcpkg\installed\x64-windows\bin` on `PATH` when running the binary.

Verify the build (and run GPU tests if you have an NVIDIA GPU attached):

```bat
build\extensa.exe --version
build\extensa-test.exe --cpu-only
```

## 2. Download weights

Pull the raw Hugging Face safetensors directly onto your local NVMe SSD (no GGUF conversion needed; `--dflash` is optional but gives a large decode speedup):

```bat
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir C:\models\qwen4-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir C:\models\qwen4-dflash2
```

## 3. Run Extensa

Start the local OpenAI + Anthropic API server:

```bat
build\extensa.exe serve C:\models\qwen4-nvfp4 ^
  --dflash C:\models\qwen4-dflash2 ^
  --ctx 131072 --idle-sleep 300
```

Or run a one-shot generation test:

```bat
build\extensa.exe generate C:\models\qwen4-nvfp4 ^
  --dflash C:\models\qwen4-dflash2 ^
  --prompt "Write a C++20 lock-free ring buffer." --effort low --temp 0.0 --max-tokens 256
```

Connect coding agents automatically with `build\extensa.exe setup <pi|omp|claude-code|codex|opencode> --ctx 131072 --apply` (omit `--apply` to preview first).

## Performance tips & troubleshooting on Windows

- **Always pass `--dflash`:** Without the DFlash2 drafter, single-stream decode is significantly slower on 8 GB GPUs.
- **Let the warm expert profile populate:** The very first prompt on a fresh install starts with a cold expert cache. Extensa saves hot-expert profiles under `%LOCALAPPDATA%\extensa\warm-cache\`, so subsequent prompts and restarts start warm and run much faster.
- **Keep weights on local NTFS NVMe:** PLE streaming uses native Windows unbuffered IOCP reads by default. If your filesystem or antivirus interferes with unbuffered I/O, try `--buffered-ple` (or add a Windows Defender exclusion for your model folder and `%LOCALAPPDATA%\extensa`).
- **Desktop VRAM headroom (WDDM):** On 8 GB cards with browsers or Electron apps open, Windows WDDM reserves extra VRAM and may reduce the number of VRAM-resident MoE expert slots. Close heavy GPU apps for peak speed, or pass `--vram-headroom 256` if you see VRAM jitter across runs.
- **Laptop power mode:** Plug in and use **Balanced** or **Best Performance** power mode — Battery Saver throttles both CPU MoE worker threads and GPU boost clocks.
- **Reporting a Windows issue:** Run `build\extensa.exe doctor` and include your exact command line plus the startup `vram_cache=<N>/10240 slots`, `cache hit %`, and timing lines from stderr.
