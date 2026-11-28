# DeepInfer-ECS

**ECS = Expert Coordination System。让一个装不进显存的 MoE 大模型，在你已有的显卡上跑起来。**

[![release](https://img.shields.io/badge/release-v1.2.0-blue)](https://github.com/umouyoumou-del/DeepInfer-ECS/releases)
[![license](https://img.shields.io/badge/license-Apache--2.0%20%2B%20commercial%20terms-orange)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-green)](pyproject.toml)
[![cuda](https://img.shields.io/badge/CUDA-12.x-76b900)](docs/LONG_CONTEXT_1M.md)
[![aether](https://img.shields.io/badge/aether-v0.4.0-purple)](https://github.com/umouyoumou-del/Aether/releases/tag/v0.4.0)

**环境**：Python 3.10+ · CUDA 12.x · **Aether 0.4.0（必需）** · NVIDIA A2 15 GB（实测卡）

```
NVIDIA A2 15 GB · SM 锁 997 MHz · 实测纯读带宽 175 GB/s
Nyx-RP-9B Q4_K_M      →  28.3–29.2 tok/s，MTP-1 最高 48.2 tok/s（已贴带宽墙）
批量解码 B=64（冷态）  →  334.5 tok/s（目标 300 达成）；持续负载 210–253 tok/s（governor 降频）
Qwen3.5-4B Q4_K_M     →  48.2–49.2 tok/s（llama.cpp 24.3，2.0×），显存 3.07 GiB
OLMoE-1B-7B Q4_K_M    →  51.4 tok/s fused
Aether 0.4.0 移植回归  →  22354 断言 / 0 失败
```

> **English** — DeepInfer-ECS is an inference stack for Mixture-of-Experts models on
> memory-constrained GPUs. It keeps attention, KV cache and hot experts on the GPU while
> routing cold experts from host memory or a second card, so a 9.65 GiB MoE model runs in
> 2.23 GiB of VRAM. It also serves contexts of millions of tokens with full recall, and
> exposes an OpenAI-compatible API. Free for personal, academic and other non-commercial
> use; commercial use requires a license (see [LICENSE §10](LICENSE) and
> [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)).

---

## 1. 这个项目解决什么问题

MoE 模型的参数量和激活量差一个数量级：DeepSeek-V2-Lite 有 15.7B 参数，但每个 token 只走
2.4B。理论上这非常适合小显存设备，实际上直接跑就会 OOM——因为**权重总量**仍然要有人放。

ECS 的做法不是"再写一个推理框架"，而是**在已有的 engine 之上加一层协调者**：谁放在显存、
谁留在内存、谁放到第二张卡、什么时候预取，由一个显式的 placement 层决定，而不是靠 allocator
碰运气。三道墙分别这样处理：

| 墙 | 现象 | ECS 的处理 |
|---|---|---|
| **显存墙** | 9.65 GiB 权重 vs 4 GiB 显存 | 分级专家存储 + 流式供给：packed expert 直接从 pinned 内存进 kernel，不 materialize 成 FP16；双 slot 预取把 H2D 藏在计算后面 |
| **上下文墙** | KV 每 token 324 KiB（展开形式） | 把 MLA 当 MLA 用，只缓存共享 latent：17.3 KiB/token（fp8）；超出显存的部分换到锁页主机内存，2M/3M/4M 逐级外溢 |
| **并发墙** | 单请求 decode 只有 4 token/s | paged KV + 连续批处理 + 前缀共享；双卡把专家下放到第二张卡，8 并发聚合 25.90 token/s（单卡的 6.17 倍） |

## 2. 实测数据（NVIDIA A2 15 GB）

所有数字都在单卡 A2 上实测，SM 被 `thermal-governor.timer` 锁在 ≤1000 MHz（实测全程 997 MHz、
53–59 °C），torch 纯读带宽 175 GB/s、GEMV 形状 113.8 GB/s。机器上的 `qwenjev` 服务始终 active，
每次实测只占卡 1–5 分钟，跑完即停。可复现脚本与原始数据见
[`aether/a2_gate/`](aether/a2_gate/) 和 [`aether/PORTING_STATUS.md`](aether/PORTING_STATUS.md)。

| 场景 | 量化 / 显存 | 结果 |
|---|---|---|
| Nyx-RP-9B，DeepInfer 快路径 plain | Q4_K_M，权重 5.93 GiB + 草稿头 487 MiB | **28.3–29.2 tok/s**（35.2 ms/step），已贴带宽墙 |
| 同上，MTP-1 投机（4 条提示） | 同上 | **35.1–48.2 tok/s**，接受率 0.41–0.94，均值 41.0；逐字与 plain 一致 4/4 |
| Qwen3.5-4B，DeepInfer 快路径（本版新增） | Q4_K_M，3.07 GiB | **48.2–49.2 tok/s**（20.7 ms/step），llama.cpp 24.3 → **2.0×** |
| OLMoE-1B-7B，fused 路径 | Q4_K_M，0.741 GB/token | **51.4 tok/s**，等效 38.1 GB/s；eager 23.5、graph 43.9 |
| OLMoE + 530M 草稿投机（题目 τ=1.4） | 530M Q4_0 353 MiB | **40.5 tok/s**（0.50×），真实接受最好 k=1 51.8（0.64×）——**不划算** |
| 显存感知门控：强制关 MTP | 同 9B | 空闲显存 3652 → **4794 MiB**（还回 1142 MiB），2782 token 判定 PASS |
| **批量解码（本版新增）**：B=64，Stream-K tensor-core GEMM | 同 9B | 峰值（冷态 1000 MHz）**334.5 tok/s**；持续（governor 降频 697–751 MHz）**238.7–253.0 tok/s**，81–83 °C 热限 |
| 同上，GEMM v7 精度与步长 | 同 9B | 误差 3–5e-4 全过、跨运行可复现；单步矩阵 155.7 → 141.2 ms（**9% ↑**） |
| Aether 移植全量回归 | 26 个脚本 | **pass=22354 / fail=0**；Aether 侧单测 85 passed |

> **4B 上快路径**是本版最大单项收益：原来 `_check_config` 拒收 `hidden_size=2560`，现在按 qtype 支持
> Q5_K / Q6_K 嵌入与 tied head，从"跑不了"到 49 tok/s。9B 的行为完全不变（8/8 逐字一致，步长不变）。

**300 TPS：单流物理不可行，批量解码已达成**：9B 单流读一遍权重就要 33–36 ms，300 TPS 需要 τ≥10，
而 MTP-1 最多 τ≤2——单流路线彻底封死。解法是**批量解码**：一次权重读取服务最多 64 路序列。
自研 Stream-K tensor-core GEMM（v1→v7 迭代，纯 MMA 峰值约 10 TFLOPS、反量化仅 4%）后，
**B=64 冷态实测 334.5 tok/s，越过 300 目标**；持续满载下 governor 降到 697–751 MHz，
实测 238.7–253.0 tok/s（81–83 °C 热限），500 MHz 时不可达。批量 prefill 只适合短提示
（每提示位占整步）。完整方法、GEMM 演进与热极限见
[`aether/PORTING_STATUS.md`](aether/PORTING_STATUS.md) 第十章，脚本与数据在
[`aether/a2_gate/batch/`](aether/a2_gate/batch/)；单流差距分析与盈亏线见第五、八章和
[`docs/300tps-融合方案.md`](docs/300tps-融合方案.md)。

诚实地说清楚劣势：**单卡 A2 上投机解码目前是负收益**——0.35 GB 的草稿每 token 要 6.26 ms
（OLMoE 一步的 51%），MoE 验证还要多读专家。免费草稿（n-gram / lookup）+ k=1 才有正收益。
ECS 的价值在分层放置、百万上下文与批处理，而不是靠投机刷单点速度。

## 3. 架构

```
                          ┌──────────────────────────────────────────┐
  HTTP / CLI  ──────────► │  apps/ + deepinfer/cli                    │
  (OpenAI 兼容)           │  server · cli · bench · longctx_service   │
                          └───────────────────┬──────────────────────┘
                                              │  requests
                          ┌───────────────────▼──────────────────────┐
                          │  engine core                              │
                          │  paged KV · 连续批处理 · 前缀缓存          │
                          │  chunked prefill ⇄ decode 双流 overlap    │
                          └───────────────────┬──────────────────────┘
                                              │  forward
                    ┌─────────────────────────▼─────────────────────────┐
                    │  model_executor                                    │
                    │  attention  │  dense MLP  │  routed experts        │
                    │  MLA / GQA  │  W4A16      │  fused Q4_K GEMV       │
                    └────────┬──────────────────────────┬────────────────┘
                             │                          │
                 ┌───────────▼──────────┐   ┌───────────▼────────────────┐
                 │  GPU 显存             │   │  ECS controller            │
                 │  hot experts · KV     │   │  tier placement / 预取      │
                 └───────────────────────┘   └───────────┬────────────────┘
                                                          │
                              ┌───────────────────────────┴────────────┐
                              ▼                     ▼                    ▼
                     pinned 主机内存         第二张 GPU           远端 worker
                     (cold experts,         (expert rank,        (transport:
                      KV spill)              38 MiB 常驻)         all-to-all)
```

| 模块 | 职责 |
|---|---|
| `deepinfer/ecs/` | **协调层本体**：`controller`（分层放置）、`worker_pool`（专家 worker 生命周期）、`transport`（all-to-all、负载均衡、容错）、`ecs_core.cpp`（C++ 侧路由） |
| `deepinfer/moe/` | DeepSeek-V2 系列 runtime：MLA、fused Q4_K/Q5_0/Q8_0 expert GEMV/GEMM、grouped kernel、prefetch pipeline、长上下文服务 |
| `deepinfer/engine/` | paged / elastic KV、block 预算、prefix cache、连续批处理调度器、CUDA Graph、投机采样（draft model + 双分布验证） |
| `deepinfer/model_executor/` | dense 架构适配：Qwen2、Llama、Mistral、Gemma、Gemma2，各带 W4A16 / mixed 变体 |
| `deepinfer/qwen35/` | Qwen3.5 混合解码器（线性注意力 + 周期性 GQA）原生 GGUF 路径 |
| `deepinfer/ling3/` | Ling-3.0（`BailingMoeV3`，124B/5.1B 激活，KDA + gated MLA）参考实现，供移植 |
| `deepinfer/cli/` | 四个命令的入口与网页前端 |
| `apps/` | 可直接跑的胶水：常驻网关、paged 调度器、投机调度器、长上下文对话 |

## 4. 安装

### 前置步骤：安装 Aether 0.4.0（必需）

Aether 0.4.0 是本项目的必需环境——`aether/` 下的控制面移植层、全量回归与 A2 实测脚本都依赖它，
无论用下面哪种部署方式都需要先装好。

```powershell
# Windows：下载 Aether-0.4.0-x64.msi 双击安装（自动加入 PATH）
# 或从源码构建：
git clone https://github.com/umouyoumou-del/Aether.git
cd Aether
powershell -ExecutionPolicy Bypass -File install.ps1 -AddToPath
```

```bash
# Linux / macOS
git clone https://github.com/umouyoumou-del/Aether.git
cd Aether && sh install.sh --add-to-path
```

Aether 编译需要本机有 Go 1.23+。验证安装：`aether --version` 应输出 `0.4.0`。
装好后再选下面任一方式部署 DeepInfer-ECS 本体。

### 方式 A：MSI（Windows，给不碰命令行的用户）

从 [Releases](https://github.com/umouyoumou-del/DeepInfer-ECS/releases) 下载
`DeepInfer-ECS-1.2.0-x64.msi`，双击安装（约 2.7 MB，per-machine，装到
`C:\Program Files\DeepInfer-ECS`）。装完在开始菜单的 **DeepInfer-ECS** 目录里有：

| 快捷方式 | 实际命令 | 作用 |
| --- | --- | --- |
| 启动 DeepInfer-ECS 服务 | `deepinfer-ecs server` | 起网页界面与 OpenAI 兼容 API，就绪后自动开浏览器（默认 `http://127.0.0.1:8080/`） |
| 终端对话 | `deepinfer-ecs cli` | 命令行里直接对话 |
| 测速 | `deepinfer-ecs bench` | 跑 prefill / decode 基准 |
| 环境信息 | `deepinfer-ecs info` | 打印 GPU、CUDA、PyTorch、CuPy 状态 |
| 卸载 DeepInfer-ECS | — | 走「应用和功能」 |

安装时会把 `C:\Program Files\DeepInfer-ECS` 加进系统 `PATH`，所以在任意终端里敲
`deepinfer-ecs` 也能用。它的参数和 `deepinfer-server` / `deepinfer-cli` 完全一致，只是多包了
一层环境引导：

```
deepinfer-ecs server -hf coder            # 起服务，模型走 HuggingFace 镜像
deepinfer-ecs cli -m .\DeepSeek-V2-Lite-Chat-Q4_K_M.gguf
deepinfer-ecs setup                        # 重建环境（升级依赖时）
deepinfer-ecs clean                        # 删掉 %LOCALAPPDATA%\DeepInfer-ECS（含 venv，数 GB）
```

**首次启动**会在 `%LOCALAPPDATA%\DeepInfer-ECS` 下建独立 venv 并联网装依赖：解压源码到
`src\`、建 `venv\`、装 PyTorch 与 CuPy（约 2–3 GB，视网络十几分钟）。这一步需要联网，且**不动**
系统里的 Python。PyTorch 默认取 PyPI 上的 Windows 轮子（自带 CUDA 12 运行时）；想指定别的
轮子渠道就设环境变量，例如
`set DEEPINFER_TORCH_INDEX=https://download.pytorch.org/whl/cu124`。

卸载 MSI **不会**删 `%LOCALAPPDATA%\DeepInfer-ECS`（那里是几 GB 的依赖，留着方便重装）。要彻底
清干净，先 `deepinfer-ecs clean` 再卸载。

要求：Windows 10/11 x64、NVIDIA 显卡 + CUDA 12 驱动、**Python 3.10+（64 位）**。
MSI 不捆绑 Python，首次启动时会在 `py -3.13 → 3.12 → 3.11 → 3.10 → python` 里找一个能用的；
一个都没有就提示你去 python.org 装。也没有预置权重，模型在首次对话时按需下载。

### 方式 B：一行脚本（Windows / Linux / WSL）

```powershell
# Windows
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/umouyoumou-del/DeepInfer-ECS/main/install.ps1 | iex"
```

```bash
# Linux / WSL
curl -fsSL https://raw.githubusercontent.com/umouyoumou-del/DeepInfer-ECS/main/install.sh | sh
```

脚本会找 Python 3.10+ → 在 `%LOCALAPPDATA%\deepinfer`（Linux 为 `~/.deepinfer`）建虚拟环境 →
按驱动支持的 CUDA 版本装 PyTorch（环境里已有 CUDA 版 PyTorch 时直接共用，省掉 3 GB 下载）→
装本包和 CuPy → 把命令加进 PATH。再跑一次就是更新。

### 方式 C：pip / 源码

```bash
pip install "deepinfer-ecs[cuda] @ git+https://github.com/umouyoumou-del/DeepInfer-ECS.git"
```

```bash
git clone https://github.com/umouyoumou-del/DeepInfer-ECS.git
cd DeepInfer-ECS
pip install -e ".[cuda]"
```

## 5. 快速开始

装好后有四个命令，对应 llama.cpp 的 `llama-cli` / `llama-server` / `llama-bench`：

| 命令 | 作用 |
|---|---|
| `deepinfer-cli` | 终端对话；`-p` 回答一个问题就退出 |
| `deepinfer-server` | 网页 + OpenAI 兼容 API，上下文可到几百万 token |
| `deepinfer-bench` | prompt 处理（pp）与生成（tg）速度表 |
| `deepinfer` | 总入口：`deepinfer cli / server / bench / pull / info` |

```bash
deepinfer info                                        # GPU、CUDA、Triton、CuPy 是否就绪
deepinfer-cli -hf coder                               # 第一次会自动下载 DeepSeek-Coder-V2-Lite Q4_K_M（10 GB）
deepinfer-cli -m DeepSeek-V2-Lite-Chat-Q4_K_M.gguf -p "法国的首都是哪里？"
deepinfer-server -hf coder                            # http://127.0.0.1:8080/
deepinfer-server -m model.gguf -c 3407872 --host 0.0.0.0 --port 6006   # 3M 上下文；对外监听时自动生成访问密钥
deepinfer-bench -m model.gguf -p 512,4096 -n 128
```

`-hf` 接受预设 `coder`、`chat`，也接受 `组织/仓库[:量化]`（默认 `Q4_K_M`）；模型还需要原仓库的
config 与 tokenizer，预设会自动拉取，其它 GGUF 用 `--meta 目录` 指定。缓存在
`~/.cache/deepinfer`（`DEEPINFER_CACHE` 可改）。

API 就是普通的 OpenAI 形状，另加长上下文专用的入口：

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"用一句话解释 MoE"}]}'

curl -s -X POST http://127.0.0.1:8080/ask \
  -H 'Content-Type: application/json' -d '{"question":"第 3 节说了什么？"}'
```

`deepinfer-server` 的长上下文页面还支持边读边问：`POST /ingest` 送文本，`/status` 看进度，
`/ask` 流式出答案并标出依据位置。

## 6. 支持的模型

| 模型族 | 路径 | 状态 |
|---|---|---|
| DeepSeek-V2-Lite / Coder-V2-Lite（MLA + MoE） | `deepinfer/moe/` | 主力路径，GGUF Q4_K_M 起 |
| Qwen2.5-3B / 7B（dense） | `model_executor/qwen2*` | W4A16 / W3A16 / mixed，含 GQA decode kernel |
| Llama / Mistral / Gemma / Gemma2 | `model_executor/*` | dense 适配 + W4A16 变体 |
| Qwen3.5（线性注意力混合解码器） | `deepinfer/qwen35/` | 原生 GGUF 直读，无需转换 |
| Ling-3.0（BailingMoeV3，KDA + gated MLA） | `deepinfer/ling3/` | 参考实现 + 权重导出，fast 路径在推进 |
| OLMoE-1B-7B | `deepinfer/moe/` | 用于带宽 / 效率研究，见 A2 报告 |

模型权重不在仓库里，也不在本项目许可范围内——请遵守各自模型卡（例如 DeepSeek-V2-Lite 的
DeepSeek Model License）。

## 7. 长上下文

MLA 的 KV 只缓存共享 latent（fp8 17.3 KiB/token，fp16 30.4 KiB/token），配合 DCA、有界编码
（每个 token 只看前 96K + sink）和"定位 + 重读"，做出来的结果：

| 上下文 | KV | prefill | 召回 |
|---|---|---|---|
| 1M | 17.3 GiB，全在显存 | 8.9 min（有界） | 9/9 |
| 2M | 34.6 GiB，1.51M 显存 + 0.58M 主机 | 20.2 min | 9/9 |
| 3M | 51.9 GiB，42 GiB 锁页内存 | 25 min | 39 针 21 题 21/21 |
| 4M | 69.2 GiB，93 万显存 + 326 万主机 | 34 min | 33 针全定位，21 题 21/19 |

细节、失败案例与"为什么不是 8.6 年"的算账，都在
[`docs/LONG_CONTEXT_1M.md`](docs/LONG_CONTEXT_1M.md)。

## 8. 项目结构

```
deepinfer/            包本体（import 名仍是 deepinfer）
  ecs/                专家协调层：controller / worker_pool / transport / C++ core
  moe/                DeepSeek-V2 runtime、fused expert kernel、长上下文服务
  engine/             paged KV、调度器、CUDA Graph、投机采样
  model_executor/     dense 架构适配
  qwen35/  ling3/     新模型族
  cli/                四个命令 + 网页
apps/                 可运行的应用胶水
aether/               Aether 语言移植层与 A2 实测留档（PORTING_STATUS.md、a2_gate/）
launcher/             MSI 里的启动器（Go，单文件 exe，负责建环境）
installer/            WiX 定义与打 MSI 的脚本
docs/                 设计文档、实测报告、论文稿
scripts/              可复现的测速与剖析脚本
tests/                pytest
```

自己打 MSI：

```powershell
powershell -ExecutionPolicy Bypass -File installer\build-msi.ps1
# 产物 dist\DeepInfer-ECS-1.2.0-x64.msi，脚本会顺带 go build 与 zip 源码包
```

## 9. Aether 0.4.0 移植层

仓库里的 `aether/` 是 DeepInfer-ECS 控制面的 **Aether 语言移植**（Aether 是一种把类 Python 源码
翻译成 Go 的语言），与 Python 正源逐位对齐，目前已移植完 14 个模块（调度、投机采样、MoE、
长上下文、model_probe 等）。这是本项目必需的组成部分，全量回归与 A2 实测结果都出自这里。

需要 **Aether 0.4.0**（[发布页](https://github.com/umouyoumou-del/Aether/releases/tag/v0.4.0)），
按[第 4 节前置步骤](#4-安装)安装。
Windows 下载 `Aether-0.4.0-x64.msi` 双击安装（自动加 PATH，编译仍需本机有 Go 1.23+）；
Linux / macOS 从源码装：

```bash
git clone https://github.com/umouyoumou-del/Aether.git
cd Aether && sh install.sh --add-to-path
```

装好后即可运行移植层的用例与全量回归（在仓库根目录）：

```bash
aether run aether/model_probe.ae          # 模型探测：2078 条断言
aether test aether/specdecode/draft_policy.ae
cd aether && ./run_tests.sh               # 26 个脚本，pass=22354 / fail=0
```

Aether 0.4.0 新增的 `fnmatch` / `glob` 模块、Python 兼容的 `random.Random`、
`str.lower()` 完整 Unicode 映射与 `os.read_text()` 等，都是为对齐移植层行为加的。
A2 上的实测留档（快路径支持 4B、显存感知门控、投机解码盈亏线）在
[`aether/PORTING_STATUS.md`](aether/PORTING_STATUS.md) 和 [`aether/a2_gate/`](aether/a2_gate/)。

## 10. 已知限制

- **状态是 Alpha**：接口会变，`docs/` 里的实验记录比代码更"新"是常态。
- **Windows 走 WDDM**：显存不足时会静默换页而不是报错，测速前请确认没有别的进程占卡。
- **双卡无 P2P**：跨卡激活走 PCIe，专家并行的收益来自并发而不是单请求延迟。
- **未验证** SM90（Hopper）与 AMD / 摩尔线程等非 NVIDIA 平台；CUDA kernel 走 CuPy NVRTC，
  理论上只需验证不需移植，但没有实机数据。
- **MSI 不捆绑 Python 与模型权重**：首次启动需要联网装依赖，模型要单独下载。
- 单请求速度不是强项：装不下模型的设备上，纯 CPU 的 llama.cpp 更快。

## 11. 许可

**Apache License 2.0 + 第 10 条商用限制**（SPDX：`LicenseRef-DeepInfer-ECS-1.0`）。

| 用途 | 是否需要授权 |
|---|---|
| 个人学习、折腾、跑模型 | 免费，不需要 |
| 教学、学术研究、论文 | 免费，不需要 |
| 非营利组织内部、非商业开源项目 | 免费，不需要 |
| 公司内部 ≤30 天可行性评估 | 免费，不需要 |
| 公司生产环境、对外产品、SaaS / API / 一体机 | **需要书面商业授权** |

申请方式与常见问题见 [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)；完整条款见
[LICENSE](LICENSE) 第 10 条。第 10 条只约束本项目作者拥有著作权的部分；源自上游
Apache-2.0 项目的代码仍按 Apache-2.0 授权，第三方依赖（PyTorch、transformers、gguf 等）
各自遵循原许可，见 [NOTICE](NOTICE)。

## 12. 致谢与出处

本项目的 engine 分层与 `model_executor` 接口来自 [DeepInfer](https://gitee.com/mirrors/DeepInfer)
（Apache-2.0）；ECS 的协调层、paged KV、长上下文路径、Qwen3.5 / Ling-3.0 支持与全部实测数据
是本仓库的原创工作。CUDA kernel 通过 CuPy NVRTC 在运行时编译，没有绑定特定架构。

如果这个项目帮你把模型跑起来了，欢迎在 [Issues](https://github.com/umouyoumou-del/DeepInfer-ECS/issues)
里说说你的配置和速度——这些数据比 star 有用。
