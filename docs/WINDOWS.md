# Running Extensa on Windows

Extensa builds and runs **natively on Windows 10/11 (x64)** using MSVC, NVCC, Ninja, and native Windows IOCP async I/O. Windows and Linux share the same C++20/CUDA engine and get every update together.

Prebuilt Windows x64 static (`/MT`) dual-model (`qwen4_moe,mistral5`) `.zip` archives (`sm_86` RTX 30, `sm_89` RTX 40, `sm_120a` RTX 50) are built by `.github/workflows/release.yml` and published on [GitHub Releases](https://github.com/dialectmaterial/extensa/releases/tag/v1.1.0). Older GPUs (`sm_61` Pascal, `sm_75` Turing, `sm_80` Ampere) and custom builds compile from source below.

> **Avoid WSL2 for inference.** Running the Linux binary inside WSL2 adds paravirtualized CUDA/WDDM overhead and much higher disk latency (especially across `/mnt/c`, where `O_DIRECT` is unavailable), which heavily throttles the 19.1 GiB per-layer embedding (PLE) stream and CPU↔GPU MoE overlap. Build natively on Windows instead.

## Requirements

- **GPU:** NVIDIA GPU with `>= 8 GB` VRAM (`sm_61` Pascal through `sm_120a`/`sm_121a` Blackwell).
  - **RTX 50 series (`sm_120a`):** CUDA Toolkit **13.0+** (13.1 recommended) and driver **580+**.
  - **RTX 40 and older (`sm_61`–`sm_89`):** CUDA Toolkit **12.8+** and driver **570+** (or matching 12.x driver).
  - **Pascal (`sm_61`, GTX 10 series):** use CUDA Toolkit **12.x**; CUDA 13 can no longer compile for Pascal. Pass `--cuda-path` to `configure.py` if it picks another toolkit.
- **CPU & RAM:** x86_64 CPU with `AVX2` + `FMA` + `F16C`. **32 GB RAM** is recommended for 8–16 GB GPUs (`--expert-store mmap` is Linux-only).
- **Storage:** ~55 GB free on a **local NTFS NVMe SSD** (avoid HDDs, external USB drives, or network mounts — PLE rows stream from disk).
- **Build tools (only needed if building from source):**
  - **Visual Studio 2022** (or Build Tools for VS 2022) with the **Desktop development with C++** workload. *(Note: CUDA 12.8's `cudafe++` fails against VS 2026 / MSVC 14.52 STL headers — use VS 2022.)*
  - **Python 3** (used only by `configure.py`, never at runtime).
  - **Ninja** (`winget install Ninja-build.Ninja` or `choco install ninja`).
  - **vcpkg** for PCRE2 (`git clone https://github.com/microsoft/vcpkg C:\vcpkg && C:\vcpkg\bootstrap-vcpkg.bat`).

## 1. Install `extensa.exe`

### Option A — Prebuilt Windows x64 `.zip` (RTX 30 / 40 / 50, no Visual Studio needed)

Download the matching `extensa-windows-x86_64-sm_<arch>.zip` and `.zip.sha256` from [GitHub Releases](https://github.com/dialectmaterial/extensa/releases) (`sm_86` for RTX 30, `sm_89` for RTX 40, `sm_120a` for RTX 50). The archive ships a static `/MT` + static-PCRE2 binary, so the only runtime dependency is the matching NVIDIA driver and CUDA runtime + cuBLAS DLLs on `PATH` (`cudart64_12.dll` / `cublas64_12.dll` / `cublasLt64_12.dll` in `%CUDA_PATH%\bin` for `sm_86`/`sm_89`; `_13.dll` in `%CUDA_PATH%\bin\x64` for `sm_120a`, included with the CUDA Toolkit).

Verify and unpack in PowerShell:

```powershell
$pkg = "extensa-windows-x86_64-sm_89"  # or sm_86 / sm_120a
$want = (Get-Content "$pkg.zip.sha256").Split()[0].ToLower()
$got  = (Get-FileHash "$pkg.zip" -Algorithm SHA256).Hash.ToLower()
if ($got -ne $want) { throw "SHA-256 mismatch: got $got, want $want" }
Expand-Archive "$pkg.zip" -DestinationPath . -Force
Set-Location $pkg
.\extensa.exe --version
```

### Option B — Build from source (all NVIDIA GPUs `sm_61`–`sm_121a`)

Open an **x64 Native Tools Command Prompt for VS 2022** (from the Start Menu) and run:

```bat
C:\vcpkg\vcpkg.exe install pcre2:x64-windows-static

git clone --branch v1.1.0 https://github.com/dialectmaterial/extensa.git
cd extensa
python configure.py --models=qwen4_moe,mistral5 --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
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

Pull raw Hugging Face safetensors directly onto your local NVMe SSD (no GGUF conversion or repacking needed).

**Qwen4-35B-A3B** (`--dflash` gives a large lossless decode speedup and `--lora` adds the 45 MiB coding-agent adapter at 0 MiB extra VRAM):

```bat
hf download RadixArk/Qwen4-35B-A3B-NVFP4                  --local-dir C:\models\qwen4-nvfp4
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2 --local-dir C:\models\qwen4-dflash2
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA    --local-dir C:\models\qwen4-lora
```

**Mistral 5 / NemoChonk-Nano-95B-A7B** (plus optional 0-KV long-context DFly2 drafter):

```bat
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview      --local-dir C:\models\nemochonk
hf download sharar-project/NemoChonk-Nano-95B-A7B-DFly2   --local-dir C:\models\nemochonk-dfly2
```

## 3. Run Extensa

Start the local OpenAI + Anthropic + Gemini API server (replace `extensa.exe` with `build\extensa.exe` if you built from source):

```bat
:: Qwen4-35B-A3B (omit --lora to run the base model alone)
extensa.exe serve C:\models\qwen4-nvfp4 ^
  --lora C:\models\qwen4-lora ^
  --dflash C:\models\qwen4-dflash2 ^
  --ctx 131072 --lazy-start --idle-sleep 300

:: Mistral 5 / NemoChonk-Nano-95B-A7B
extensa.exe serve C:\models\nemochonk ^
  --dflash C:\models\nemochonk-dfly2 ^
  --ctx 131072 --lazy-start --idle-sleep 300
```

Or run a one-shot generation test:

```bat
extensa.exe generate C:\models\qwen4-nvfp4 ^
  --lora C:\models\qwen4-lora ^
  --dflash C:\models\qwen4-dflash2 ^
  --prompt "Write a C++20 lock-free ring buffer." --effort low --temp 0.0 --max-tokens 256
```

Connect coding agents automatically with `extensa.exe setup <pi|omp|claude-code|codex|opencode|aider> --ctx 131072 --apply` (omit `--apply` to preview first).

## Performance tips & troubleshooting on Windows

- **Always pass `--dflash`:** Without the DFlash2 drafter, single-stream decode is significantly slower on 8 GB GPUs.
- **Let the warm expert profile populate:** The very first prompt on a fresh install starts with a cold expert cache. Extensa saves hot-expert profiles under `%LOCALAPPDATA%\extensa\warm-cache\`, so subsequent prompts and restarts start warm and run much faster.
- **Keep weights on local NTFS NVMe:** PLE streaming uses native Windows unbuffered IOCP reads by default. If your filesystem or antivirus interferes with unbuffered I/O, try `--buffered-ple` (or add a Windows Defender exclusion for your model folder and `%LOCALAPPDATA%\extensa`).
- **Desktop VRAM headroom (WDDM):** On 8 GB cards with browsers or Electron apps open, Windows WDDM reserves extra VRAM and may reduce the number of VRAM-resident MoE expert slots. Close heavy GPU apps for peak speed, or pass `--vram-headroom 256` if you see VRAM jitter across runs.
- **Laptop power mode:** Plug in and use **Balanced** or **Best Performance** power mode — Battery Saver throttles both CPU MoE worker threads and GPU boost clocks.
- **Reporting a Windows issue:** Run `build\extensa.exe doctor` and include your exact command line plus the startup `vram_cache=<N>/10240 slots`, `cache hit %`, and timing lines from stderr.
