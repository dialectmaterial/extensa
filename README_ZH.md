<p align="center">
  <img src="assets/descartes-extensa-hero.png" alt="Extensa — 笛卡尔半色调横幅" width="100%">
</p>

<p align="center">
  <em>"This world, that is, the whole universe of corporeal substance, has no limits to its extension."</em><br>
  —— 勒内·笛卡尔，《哲学原理》第二部分第 21 节（1644）
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-222222?style=flat-square" alt="Apache-2.0"></a>
  <a href="https://github.com/dialectmaterial/extensa/releases/latest"><img src="https://img.shields.io/github/v/release/dialectmaterial/extensa?style=flat-square&color=222222&label=release" alt="Latest Release"></a>
  <a href="configure.py"><img src="https://img.shields.io/badge/CUDA-sm__61%20%E2%86%92%20sm__121a%20%C2%B7%208%20GB%20VRAM-222222?style=flat-square" alt="CUDA sm_61 to sm_121a · 8 GB VRAM"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <strong>简体中文</strong> ·
  <a href="https://extensa.run">官网</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#三大组件">三大组件</a> ·
  <a href="#实测基准">实测基准</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="#参与贡献">参与贡献</a>
</p>

**Extensa** 是面向 **Qwen4-35B-A3B** 与 **Mistral 5 / NemoChonk-Nano-95B-A7B** 的本地 AI 编程全栈系统：原生引擎、编程 LoRA 与投机解码草稿模型协同设计，直接从 Hugging Face 原始 safetensors 权重启动，零 Python 运行时依赖。在 131K 上下文、无损校验下，Qwen4-35B-A3B 在 RTX 5090 单流代码编辑最高可达 **2,557 tok/s**，32 路并发批处理可达 **4,365 tok/s**，8 GB 笔记本独显（RTX 5060 Laptop）最高可达 **432 tok/s**；同时在 8–32 GB 显卡上免重打包直读运行 **NemoChonk-Nano-95B-A7B**。

<a id="三大组件"></a>

![三大组件，一套系统](assets/stack-system.png)

- **01 · [Extensa 推理引擎](https://github.com/dialectmaterial/extensa)：** 原生 C++20/CUDA 运行时，直读 Hugging Face 原始权重（无需转 GGUF）。同一份二进制自动适配 8 GB 笔记本混合分层到 32 GB 工作站全显存 CUDA Graph，原生提供 OpenAI、Anthropic 与 Gemini `/v1beta` 接口。
- **02 · [Extensa 编程 LoRA](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA)：** 从零 RFT 训练的 45 MiB 编程适配器，加载时直接合并进 BF16 稠密权重，**零额外显存占用**；在长会话 Agent 任务中显著减少 30 轮死循环（`7/60 → 0/60`，汇总 `16/180 → 1/120`），中位解题耗时降低 22%。
- **03 · [Extensa 7-Tap 草稿模型](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2)：** 量化感知训练（QAT）的 7-tap DFlash2 投机解码草稿模型，严格按目标模型概率分布无损校验，将 8 GB 笔记本冷启动解码速度提升近三倍（`2.73×`），并与编程 LoRA 联合调优。

[`v1.2.0`](https://github.com/dialectmaterial/extensa/releases/tag/v1.2.0) 提供双模型预编译 Linux 与 Windows 二进制包（`qwen4_moe,mistral5`，覆盖 `sm_86` RTX 30 / `sm_89` RTX 40 / `sm_120a` RTX 50），新增 **共享前缀连续批处理**（`--max-concurrency` 在 RTX 5090 达 `C=32` 合计 **4,059–4,365 tok/s** 贪心 / **3,264–3,370 tok/s** 采样，8 GB 显存自动限制 `C<=4` 弹性借用池，支持 OpenAI `n=K` 分叉与 `logprobs`，32K 预填充下短轮次抢占首字延迟 **71 ms**）、**`< 9 ms` 零重启比特精确 LoRA 热切换**（`--lora-hotswap`）、**Qwen4 `V=16/32` 宽窗口校验**（RTX 5090 代码编辑 **2,480–2,557 tok/s**）、**Mistral 5 `L-1` DMA 预取**、**`extensa setup aider`**，以及源码可选编译的独立 **Vulkan 1.3** 后端（`--vulkan`，无需 CUDA）。

- **Hugging Face 完整合集：** [Extensa v1.0.0 — Local Qwen4-35B-A3B Coding Stack](https://huggingface.co/collections/dialectmaterial/extensa-v100-local-qwen4-35b-a3b-coding-stack-6b364d0c2d943a79cb6232ae)
- **在线交互体验（零 GPU Space）：** [Extensa Live Speed & Stack Builder](https://huggingface.co/spaces/dialectmaterial/extensa-live-speed) · [extensa.run](https://extensa.run)

## 快速开始

Linux x86_64 · NVIDIA RTX 30 / 40 / 50 系列（8 GB+ 显存）· 16 GB+ 内存（推荐 32 GB）· 约 56 GB 可用磁盘空间

```bash
# 1. 一键安装 Extensa v1.2.0、基座 NVFP4 权重、编程 LoRA 与 7-Tap 草稿模型
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.2.0/install.sh | bash -s -- --preset coding

# 2. 启动本地服务（终端 A；空闲 300 秒后自动释放 100% 显存至 0 MiB）
~/.local/bin/extensa serve ~/.local/share/extensa/base \
  --ctx 131072 --lazy-start --idle-sleep 300 \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8

# 3. 一键接入编程 Agent（终端 B；支持 pi / opencode / omp / codex / claude-code / aider）
~/.local/bin/extensa setup pi --ctx 131072 --apply
```

默认监听 `http://127.0.0.1:8087`（模型 ID `qwen4-35b-a3b`，默认单请求 `c=1`，可按需添加 `--max-concurrency 32` / `--max-concurrency 4` 开启连续批处理，或 `--lora-hotswap` 开启 `< 9 ms` 热切换）。可用 `extensa setup <agent> --ctx 131072 --apply` 接入 **Pi、OpenCode、Oh My Pi、Codex CLI、Claude Code、Aider**（针对 Claude Code 会自动关闭并剥离导致本地前缀缓存每轮失效的 `x-anthropic-billing-header` 动态头），或运行 `extensa doctor` 诊断环境。

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8087" ANTHROPIC_API_KEY="local-extensa"
export OPENAI_BASE_URL="http://127.0.0.1:8087/v1"  OPENAI_API_KEY="local-extensa"
export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:8087" GEMINI_API_KEY="local-extensa"
```

### 快速开始 — Mistral 5 / NemoChonk-Nano-95B-A7B

同一份 `v1.2.0` 双模型二进制（Linux `.tar.gz` 或 Windows `.zip`）可直接从 Hugging Face 原始 safetensors 权重启动 **NemoChonk-Nano-95B-A7B**（`0 B` 离线重打包）：

```bash
# 1. 仅安装 v1.2.0 双模型二进制（不下载 Qwen4 权重）
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.2.0/install.sh | bash -s -- --binary-only

# 2. 下载原始权重（以及可选的 0-KV 长上下文 DFly2 草稿模型）
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview    --local-dir ~/.local/share/extensa/nemochonk
hf download sharar-project/NemoChonk-Nano-95B-A7B-DFly2 --local-dir ~/.local/share/extensa/nemochonk-dfly2

# 3. 启动本地服务（OpenAI / Anthropic / Gemini 接口）
~/.local/bin/extensa serve ~/.local/share/extensa/nemochonk \
  --dflash ~/.local/share/extensa/nemochonk-dfly2 \
  --ctx 131072 --lazy-start --idle-sleep 300
```

### 从源码编译

适用于旧卡 / 数据中心 NVIDIA GPU（`sm_61`–`sm_80`、`sm_90a`/`sm_100a`/`sm_121a`）、原生 [Windows MSVC](docs/WINDOWS.md) 或独立 Vulkan 1.3（`--vulkan`）：

```bash
# 编译与 v1.2.0 发布版一致的双模型源码（Qwen4 + Mistral 5 / NemoChonk Nano）
git clone --branch v1.2.0 https://github.com/dialectmaterial/extensa.git && cd extensa
python3 configure.py --models=qwen4_moe,mistral5 && ninja   # 或 --models=qwen4_moe / --models=mistral5 / --vulkan（无需 CUDA）
```

<details>
<summary>详细系统要求、手动下载命令与 Windows MSVC 编译指南</summary>

- **预编译 `v1.2.0` 双模型二进制（Linux `.tar.gz` 与 Windows `.zip`，`sm_86`、`sm_89`、`sm_120a`，含 `qwen4_moe,mistral5`）：**
  - **系统与 CPU：** Linux x86_64（`glibc 2.39+`，Ubuntu 24.04+），CPU 需支持 `AVX2`、`FMA`、`F16C`（自动检测 `AVX-VNNI`）。
  - **系统库：** `liburing2` 与 `libpcre2-8-0`。
  - **RTX 30（`sm_86`）与 RTX 40（`sm_89`）：** NVIDIA 驱动 **570+** + **CUDA 12.8 运行时与 cuBLAS**。
  - **RTX 50（`sm_120a`）：** NVIDIA 驱动 **580+** + **CUDA 13.1 运行时与 cuBLAS**。
- **低内存主机与默认策略：** `--spec-window 8` 与 `--kv-mode auto` 为默认值（`<= 10 GB` 显存且 `--ctx >= 32768` 时自动选 `int4`，`>= 12 GB` 显存自动选 `int8`）。Linux 内存 `< 30 GB` 时添加 `--expert-store mmap`（`install.sh` 会自动提示并启用，约需 75 GB 磁盘空间）；若文件系统不支持 `O_DIRECT`（如 ZFS、overlayfs、tmpfs、WSL2），请加 `--buffered-ple`。
- **手动下载（不使用 `install.sh`）：**
  ```bash
  hf download RadixArk/Qwen4-35B-A3B-NVFP4                  --local-dir ~/.local/share/extensa/base
  hf download dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA    --local-dir ~/.local/share/extensa/lora
  hf download dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2 --local-dir ~/.local/share/extensa/dflash2-b8
  ```
- **Windows 原生编译（MSVC + Ninja + IOCP，详见 [`docs/WINDOWS.md`](docs/WINDOWS.md)）：** 在 VS 2022 `x64 Native Tools Command Prompt` 中执行：
  ```bat
  vcpkg install pcre2:x64-windows-static
  python configure.py --models=qwen4_moe,mistral5 --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
  ninja
  build\extensa-test.exe --cpu-only
  ```

</details>

<a id="实测基准"></a>

## 实测基准

**Qwen4-35B-A3B** 全栈（131K 上下文，4-bit `NVFP4-g16 + RHT-256` KV，8 GB 笔记本显存峰值 **7.3 GB**；`v1.2.0` 新增 `V=16/32` 宽窗口校验、`C=1..32` 连续批处理与 `8.5–8.8 ms` 比特精确 LoRA 热切换）：

| Qwen4-35B-A3B 测试场景（严格无损校验 `--spec-relaxed` 关闭） | RTX 5090 (32 GB) | RTX 5060 Laptop (8 GB) |
|---|---:|---:|
| **批量并发生成（`C=32` 贪心 / `T=0.7`）** | **4,059–4,365 tok/s** *（`T=0.7` 3,264–3,370）* | **`C<=4` 弹性池** *（191 ms TTFT）* |
| **代码编辑（`V=16/32` 宽窗口，`T=0`）** | **2,480–2,557 tok/s** *（较 `V=8` +83–88%）* | **391 tok/s** *（峰值 432，`V=8`）* |
| **代码编辑（`V=8`，`T=0` / `T=0.7`）** | **1,481 tok/s** *（峰值 1,542）* | **391 tok/s** *（峰值 432）* |
| **从零写代码（冷提示词）** | **825–892 tok/s** | **235–243 tok/s** |
| **日常对话（冷提示词）** | **631–690 tok/s** | **154 tok/s** *（峰值 208）* |
| **长上下文预填充（15.7K）** | **29,482 tok/s** *（峰值 29,641）* | **5,947 tok/s** *（峰值 5,973）* |
| **零重启 LoRA 热切换（`--lora-hotswap`）** | **8.5–8.8 ms 应用 / 1.9 ms 还原** *（比特精确）* | 支持（`0 ms` 解码开销） |

**Mistral 5 / NemoChonk-Nano-95B-A7B（`v1.1.0`–`v1.2.0`）** 直读 Hugging Face 原始 safetensors（`0 B` 离线重打包，Blackwell FP4 预填充，`v1.2.0` `L-1` DMA 预取在 RTX 5090 提速 `+6.3% / +11.1%`，零常驻显存 Pixtral 1.67B 视觉）：

| NemoChonk-Nano-95B-A7B 测试场景 | RTX 5090 (32 GB) | RTX 5060 Laptop (8 GB) |
|---|---:|---:|
| **代码编辑（`Lookup` + `SAM` 级联）** | **660 tok/s** *（峰值 662）* | **33.4 tok/s** *（14.5 tok/轮）* |
| **热数学推理（`tlwu` DFlash2，`T=0`）** | **320 tok/s** *（纯解码 272）* | **42.8 tok/s** *（峰值 46.7）* |
| **编程与对话（`T=0` / `T=1.0`）** | **239–266 tok/s** | **27–43 tok/s** |
| **长上下文预填充（30K FP4）** | **18,532 tok/s** *（1.62 s）* | **2,619 tok/s** *（11.5 s）* |
| **128K `sharar` 0-KV DFly2 解码 / 预填充** | **71.5 / 15,199 tok/s** | **14.9 / 2,024 tok/s** |

所有解码速度均关闭 `--spec-relaxed`（严格保持引擎目标分布），双模型均通过量化保真度门禁（`KLD <= 0.025`）；完整双卡实测日志见 [`docs/HISTORY.md`](docs/HISTORY.md)，Qwen4 LoRA 评测与草稿模型统计检验见 [Extensa Drafter](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2) 与 [Extensa Coding LoRA](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA) 模型卡。

<details>
<summary><strong>双卡一键复现结果（<code>reproduce_v1.sh</code>）与口径说明</strong></summary>

使用 [`scripts/reproduce_v1.sh`](https://github.com/dialectmaterial/extensa/blob/v1.0.0/scripts/reproduce_v1.sh) 在本地 CUDA 13.5 源码编译的 `v1.0.0` 上实测（单进程冷启动，`EXTENSA_SUFFIX_CACHE=0`，`ctx=131072`，`--kv-mode int4`，`effort=off`）：

| 指标（`reproduce_v1.sh`，完整 `v1.0.0` 栈） | RTX 5090 (32 GB) | RTX 5060 Laptop (8 GB) |
|---|---:|---:|
| 纯解码（`B=1`，`T=0.0`，无草稿模型） | 416.83 tok/s | 85.37 tok/s |
| **开启 Extensa 草稿模型（`T=0.0` 贪心）** | **759.63 tok/s (1.82×)** | **232.67 tok/s (2.73×)** |
| **开启 Extensa 草稿模型（`T=0.7` 采样）** | **706.41 tok/s** | **254.36 tok/s** |
| 每轮接受 token 数（`T=0.0` / `T=0.7`） | 3.70 / 3.39 | 3.43 / 3.92 |
| KLD（对比 `EXTENSA_DENSE_BF16=1` BF16 稠密 + NVFP4 MoE + INT8 KV，3,321 行，门禁 `<= 0.025`） | **PASS**（`0.01966`，p95 `0.0911`，top-1 `95.6%`，top-5 `99.94%`） | **PASS**（`0.02131`，p95 `0.0965`，top-1 `96.1%`，top-5 `100.0%`） |
| 峰值显存（`ctx=131072`） | 22,792 MiB | 7,318 MiB |
| `--lazy-start` / `--idle-sleep` 空闲显存（唤醒耗时） | 0 / 0 MiB（约 2 秒） | 0 / 0 MiB（约 4 秒） |

本地一键复现命令：

```bash
git checkout v1.0.0
./scripts/reproduce_v1.sh \
  --bin ~/.local/bin/extensa \
  --model ~/.local/share/extensa/base \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8 \
  --kv-mode int4 --ctx 131072
```

*口径透明声明：* KLD 对照基准保留了上游 NVFP4 路由专家（仅将稠密层恢复为 BF16、KV 恢复为 INT8），用于衡量引擎自身的稠密/KV 量化误差而非全量 BF16 误差；项目目前没有云端 GPU CI，所有 GPU 数据均来自作者实机并可通过 `reproduce_v1.sh` 自行验证。

</details>

<a id="工作原理"></a>

## 工作原理

- **8 GB 笔记本到 32 GB 工作站，直读 safetensors：** 44 GB 权重中约 19.1 GB 为第 1 层 PLE 词嵌入查表，常驻 NVMe 并通过 `io_uring O_DIRECT` 按需流式读取；8 GB 显存内驻留约 3,090 个高频热专家（无损 `SC6` 6-bit 缩放因子压缩为每个专家节省 48 KiB）与 `Q6_32` 稠密层，未命中的冷专家由 CPU AVX2/AVX-VNNI 线程从主机内存并行计算；32 GB 显存则自动全量驻留全部 10,240 个专家并启用整步 CUDA Graph。
- **无损投机解码：** 量化感知 7-Tap [Extensa 草稿模型](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2) 搭配无损前缀/输出后缀自动机，将每轮稠密层读取分摊到最多 8 个候选 token 上，严格保持目标分布不变。
- **零显存 LoRA 加载合并：** [Extensa 编程 LoRA](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA) 仅微调 40 个全注意力层与 120 个共享专家投影（不触碰 30 层 Gated DeltaNet 与 10,240 个路由专家），加载时直接并入 BF16 稠密矩阵，运行期零额外显存、零算子开销。
- **弹性 1M 上下文与安静按需驻留：** 1K-token 分页 KV 缓存支持自动内存/NVMe 溢出与懒写入前缀缓存；空闲时释放全部显存至 `0 MiB`，不长期霸占桌面 GPU。

<a id="参与贡献"></a>

## 参与贡献 / 征集硬件实测

完整开发与 PR 规范见 [`CONTRIBUTING.md`](CONTRIBUTING.md) 与工程准则 [`EXTENSA_STYLE.md`](EXTENSA_STYLE.md)：

- **无需 GPU 也能参与：** 查看 [`no-gpu-needed`](https://github.com/dialectmaterial/extensa/issues?q=is%3Aissue+is%3Aopen+label%3Ano-gpu-needed) 与 [`good first issue`](https://github.com/dialectmaterial/extensa/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)（HTTP 服务、`extensa setup` 新 Agent 适配、CI 与测试），使用 `./build/extensa-test --cpu-only` 即可本地验证。
- **欢迎提交不同显卡实测：** 我们手里目前只有 RTX 5060 Laptop 和 RTX 5090 —— 如果你拥有 **RTX 20/30/40、GTX 10 系列、16 GB 内存主机（`--expert-store mmap`）、Windows 预编译包或独立 AMD Vulkan 显卡**，欢迎在 [GitHub Discussions #57 硬件实测总帖](https://github.com/dialectmaterial/extensa/discussions/57) 贴出你的实测数据，或认领 [`help wanted`](https://github.com/dialectmaterial/extensa/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) 任务！

## 文档与开源协议

- [`README.md`](README.md) — 英文主文档（含完整 CLI 参数、HTTP 接口与实验性后端说明）
- [`EXTENSA_STYLE.md`](EXTENSA_STYLE.md) — Extensa 工程哲学与代码准则
- [`docs/STABILITY.md`](docs/STABILITY.md) — 冻结的 `v1.0.0` CLI、HTTP API、指标与数值保真契约
- [`docs/WINDOWS.md`](docs/WINDOWS.md) — 原生 Windows（MSVC + Ninja + IOCP）编译与调优指南
- [`docs/ENV.md`](docs/ENV.md) — 完整 `EXTENSA_*` 环境变量参考
- [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`docs/HISTORY.md`](docs/HISTORY.md) · [`AGENTS.md`](AGENTS.md)

基于 [Apache License 2.0](LICENSE) 开源。架构致谢见 [NOTICE](NOTICE)。
