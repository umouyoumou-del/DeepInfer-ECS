# 交接：在 Linux 机器上继续用 Aether 重写 DeepInfer

> 读者是 Claude Code。本文所有数字都是**本机实测**，不是估计。凡标「实测」的，动手前先复跑一次确认仍然成立。
> 唯一权威的迁移方案是 `aether/PORTING_STATUS.md`（1456 行）。本文只补它没有的东西：这台机器、这次落地的差异、以及必须先修的三处。

---

## 0. 你的模型与思考强度（项目要求，先确认再动手）

- 模型：**Claude Opus 5.5**
- 思考强度：**max**

启动后第一件事：`/model` 确认是 Claude Opus 5.5，`/config` 把 Thinking 调到 max。当前会话若不是，先换再动手，不要用别的模型代跑。

---

## 1. 任务

在 `~/DeepInfer-ECS`（git 仓库 `deepinfer-sm86`，HEAD `3a077f2`）里，按 `aether/PORTING_STATUS.md` 的迁移方案，继续把 Python 实现用 **Aether（五行）** 重写。

两条硬要求：

1. **行为对齐优先于性能**。判定标准是「同一输入产生逐字节/逐位一致的输出」，不是「跑得快」。
2. **Aether 缺什么库就实现什么库**。缺能力时改 `~/aether/assets/rt/*.go` 或 `~/aether/assets/lib/*.ae`，然后**重编编译器**（`assets/**` 是 `//go:embed` 内嵌的，不重编等于没改）。已有先例见 §7。

---

## 2. 这台机器（实测，2026-11-27）

| 项 | 值 |
|---|---|
| 主机 | `ubuntu@43.173.110.177`，`VM-0-17-ubuntu`，x86_64 |
| CPU / 内存 | **2 vCPU** / 1967 MB RAM + 1987 MB swap（注意：swap 已用 ~690 MB） |
| 磁盘 | 50 G，剩 26 G |
| GPU | **无** |
| Go | 1.27.0，`~/golang/bin/go`，已软链 `/usr/local/bin/go` |
| gcc | 13.3（tensor 走 cgo 时用得上，本任务用不到） |
| Aether | **0.3.0**，`~/aether/bin/aether`，已软链 `/usr/local/bin/aether` |
| Claude Code | 2.1.326，Node v18.19.1，`~/.local/bin/claude` |
| Python | 3.12.3（**没有 torch**，基准脚本靠 `exec(源码)` 绕开 torch，见 §6） |

环境变量在 `~/.aether_env` 里（已被 `.bashrc` / `.profile` source）：`PATH` 含 `~/golang/bin`、`~/aether/bin`，并 `GOTOOLCHAIN=local`、`CGO_ENABLED=0`。

**2 核是硬约束**：Aether 每跑一个 `.ae` 都要先转 Go 再编译。单文件 `run` 约 **1–4 min**（含编译），22 个测试文件全量回归我这次没跑完，你第一件事之一就是跑一次拿基线（预计 25–40 min）。

---

## 3. 两棵树，别搞混

| 路径 | 是什么 | 能不能改 |
|---|---|---|
| `~/DeepInfer-ECS` | `deepinfer-sm86` 原仓库 + **移植层** `aether/`（129 个 `.ae`，5.5 MB） | 移植层随便改；`deepinfer/` 下的 Python **只读**（那是基准） |
| `~/aether` | Aether 语言实现（Go 写的编译器 + `assets/` 标准库与运行时） | **缺库就在这里补**，改完必须重编 |

`~/DeepInfer-ECS/aether/` 是从 Windows 工作树整棵拷过来的（公开仓库里只有提交 `3a077f2`，不含 `aether/`；`git status` 会显示 `?? aether/`，这是**故意的**，不要 `git add`，除非用户明确要求）。

方案文档：

- `aether/PORTING_STATUS.md` —— 权威方案：已完成模块表、Aether 语言坑位（§二，**动手前必读**）、可达边界（§三）
- `aether/HANDOFF_P3..P8.md` —— 每轮的具体交接与验收记录
- `aether/RECON_4_5_6.md` —— 控制面接线侦察

---

## 4. 现状：做到哪了

Windows 上 P1–P8 全部完成，**358 条断言 + 后续各轮增量全部通过**（口径见 `PORTING_STATUS.md` §一）。已移植：ECS 三件套、指标、布局、量化格式与 repr、attrdict、memory_backend、environ、olmoe_spec、gguf_split、expert_worker_pool、model_spec、qwen2_config、**gguf_table（24 种量化逐位一致）**、gguf_index、engine_type、span_index、draft_policy（169 条）。

`PORTING_STATUS.md` §三 的分界线要记住：

```
可 100% 等价移植（策略/调度/布局/格式/指标）   ← 这条线已基本拉到头
可等价但需重写数值路径（张量走 Aether 的 OpenCL）
不可等价（.cu kernel、CUDA Graph、NCCL、FP16/BF16 计算）
```

`kernels/*.cu`（11 个手写 kernel）与依赖 torch 的 134 个文件 / 41,247 行**不在移植范围**，别去碰，也别声称能对齐性能。

---

## 5. Linux 落地暴露的三处问题（我发现了但**没修**，按用户要求不碰代码，交给你）

### 5.1 测试脚本硬编码 Windows 绝对路径 —— 15 个文件

`grep -rln "X:/DeepInfer-ECS" --include=*.ae .` 命中 15 个（不含 `_archive/` 里的 3 个一次性探针）：

```
core/test_attrdict.ae          engine/test_metrics.ae         moe/test_span_index.ae
ecs/test_controller_trace.ae   moe/test_layout.ae             specdecode/test_draft_policy.ae
ecs/test_ecs_core.ae           moe/test_memory_backend.ae     test_environ.ae
engine/test_engine_type.ae     moe/test_olmoe_spec.ae         test_model_spec.ae
                                                              test_qwen2_config.ae
                                                              ecs/_probe_bits.ae
```

表现（实测）：

```
FileNotFoundError: 文件不存在：X:/DeepInfer-ECS/aether/core/expected_attrdict.json
```

**正确的写法已经在 4 个文件里了**，照抄即可：

```python
HERE = os.dirname(os.path.abspath(sys.argv[0]))
EXPECTED_PATH = os.join(HERE, "expected_xxx.json")
```

`run_tests.sh` 的注释也写明「每个脚本自行用 sys.argv[0] 定位基准 JSON，因此不依赖 cwd」——这 15 个文件是没跟上这条约定。

### 5.2 `run_tests.sh` 的默认二进制路径是 Windows 的

```bash
AETHER_BIN="${AETHER_BIN:-E:/Aether/bin/aether.exe}"
export AETHER_LIB="${AETHER_LIB:-E:/Aether/assets/lib}"
```

临时可用 `AETHER_BIN=$HOME/aether/bin/aether ./run_tests.sh` 绕过，但默认值该改成 `$HOME/aether/bin/aether` / `$HOME/aether/assets/lib`。

### 5.3 `test_gguf_index.ae` 在 Linux 上 1691 通过 / **17 失败**

```
FAIL f32_2d.path  f16_1d.path  bf16_2d.path  q4_0_2d.path  q4_k_3d_experts.path
FAIL q4_k_rank3_swapped.path  multi_mixed.path  iq3_s_2d.path  inspect.path
FAIL bad_magic  truncated_1  truncated_16  truncated_64  truncated_4096
FAIL missing_file  read_raw_bounds[missing_tensor]  expert_paths[expert_missing]
```

根因是**同一个**：基准 JSON 里记的是 Windows 绝对路径（`X:/DeepInfer-ECS/aether/moe/_fixtures_...`），Linux 上实测路径是 `/home/ubuntu/DeepInfer-ECS/...`；报错类断言（`bad_magic` / `truncated_*` / `missing_file`）的文案里也嵌了路径。

现有 `norm()` 只做了反斜杠替换，没有剥根：

```python
def norm(path: str) -> str:
    return path.replace("\\", "/")
```

修法（二选一，别混）：

- **改比较口径**：`norm()` 里把根去掉，只比较 `aether/` 之后的部分（`text.find("/aether/")` 之后），报错文案同样过一遍 `norm`；
- **或按 Linux 重生成基准**：跑 `moe/oracle_*.py` 那套（§6），但要保留 `expected_*.json` 的跨平台性，否则 Windows 侧会反过来红。

推荐第一种：断言比的是「语义路径」，不是「在哪台机器上」。

---

## 6. 方法论：照抄，别自创

这套方法是前面 8 轮反复验证出来的，核心是**基准来自原版那一行代码，不是照抄一遍**。

1. **oracle 直 exec 原版**。基准值必须由 `exec()` 执行 `deepinfer/xxx.py` 源码产生，不能手写常量。没有 torch 就用桩：

   ```python
   # oracle_model_spec.py 的做法：先装桩，再 exec 原文
   sys.modules["torch"] = types.SimpleNamespace(float16=..., bfloat16=..., float32=...)
   sys.modules["typing_extensions"] = types.SimpleNamespace(Self=object)
   exec(open("deepinfer/model_spec.py").read(), ns)
   ```

   `oracle_environ.py` 只用 `exec(源码)` 绕开包 `__init__.py` 里的 `import torch`——**模块本身干净、只是被包 `__init__` 拖进 torch** 的情况，都用这一招。

2. **断言写到「逐字节」粒度**。浮点比 `struct.pack("<d").hex()` 的位模式，不要比 `str()`（`10.0` 可能打印成 `'10'`）。字典比插入顺序，不只看键集合。

3. **变异检验**：改一处实现让它错，测试必须**精确**报出那一条。P4 起要求「5 个变异 5/5 命中」，脚本常驻（`specdecode/mutation_check_draft_policy.py`、`tests/engine/mutation_check_spec_sample.py`），因为它们修的是「改错不报错」这类语义。变异脚本会写源文件，**必须自带备份 / 哨兵 / sha256 自校验**。

4. **三层验收**（ECS 那套是模板）：结论对（断言级）→ 过程也对（轨迹逐步比对）→ 变异命中。

5. **入口函数叫 `run_all()`，不要叫 `main()`**：Aether 会自动调用模块顶层 `main()`，你若再显式调用一次，整套用例跑两遍、计数翻倍（表现为「38/38」实为 19 条）。

跑测试：

```bash
cd ~/DeepInfer-ECS/aether/moe && aether run test_gguf_index.ae          # 单文件
cd ~/DeepInfer-ECS/aether && AETHER_BIN=$HOME/aether/bin/aether ./run_tests.sh    # 全量
cat 单文件输出末尾的 "---- pass=N fail=M"
```

---

## 7. 缺库怎么补（这是「缺什么库就实现什么库」的既有做法）

`PORTING_STATUS.md` §二 记录了上一轮补过的能力，照这个形态继续：

| 文件 | 上一轮补了什么 |
|---|---|
| `assets/rt/hash.go` | 补齐 `hashlib.blake2b`（`digest_size`、`key` 语义与 Python 一致） |
| `assets/rt/rtstruct/struct.go` | 新增 `HexOf`；**修缺陷**：格式字符 `'q'` 曾与 `'Q'` 共用无符号逻辑，负数被读成 18446744073709551615 |
| `assets/rt/task.go` + `assets/lib/prelude.ae` | `WaitGroup.WaitTimeout(seconds) bool`，对应 `thread.join(timeout)` |
| `assets/lib/binpack.ae` | 暴露 `hex_of` |
| `assets/rt/str.go`、`compiler/gen_expr.go` | 新增 `ParseUint`（u64 字面量溢出） |
| `compiler/gen.go` | `knownPkgs` 注册 Go 包 `rtstruct` |

重编（Linux，本机路径）：

```bash
cd ~/aether
export PATH=$HOME/golang/bin:$PATH GOTOOLCHAIN=local CGO_ENABLED=0 GOCACHE=$HOME/.cache/go-build
go build -o bin/aether ./cmd/aether        # 约 1–2 min（2 核）
./bin/aether version                       # 应打印 Aether 0.3.0
```

**补库的三条纪律**：

1. 语义对齐 Python 标准库的**边界行为**（`key` 参数、`digest_size`、负数、空输入），不是只对齐主路径；
2. 在 `assets/lib/*.ae` 里给出与 Python 同名的绑定，让被移植代码少写 shim；
3. 每补一处，在 `PORTING_STATUS.md` §二 的表里加一行，写清「补了什么 + 为什么」。

**语言本身的坑位先去 `PORTING_STATUS.md` §二 查**，别重新踩一遍。几条高频的：

- `struct` 是关键字，不能当模块名；
- `chan[T]` 没有 `len`，用 `AtomicInt` 自己记账；
- `Mutex` 不可重入（Go 的 `sync.Mutex`），内部调用要抽出 `_locked()` 版本；
- `select` 的 case 只接受 `ch.recv()` / `ch.send(v)`，不能靠关闭通道表达完成信号；
- 接口**不做返回类型协变**，`make()` 的返回类型要写成接口类型本身；
- lambda 只有单表达式 `(x) => x * 2`，没有块体；`time` 不在 prelude；
- 模块搜索路径是「被 import 文件所在目录 → 主文件所在目录」，入口脚本别放子包里（`test_qwen2_config.ae` 必须在 `aether/` 根目录就是这个原因）。

---

## 8. 禁止事项

1. **不许改 `deepinfer/` 下的 Python 去迎合 Aether**。基准是基准，实现是实现。确有必要（例如基准本身依赖 torch 拿不到数值），走 §6.1 的桩 + `exec`，并在文档里写明为什么。
2. **不许删、跳过、弱化测试**。红了就修实现或修比较口径，不许注释掉断言。
3. **不许硬编码绝对路径**。新增测试一律 `HERE = os.dirname(os.path.abspath(sys.argv[0]))`。
4. **不许只跑部分回归就宣称全绿**。`run_tests.sh` 全量 + 汇总行贴出来。
5. **不许为了「看起来通过」改基准 JSON**。基准变了要有 oracle 重生成记录。
6. **不许 `git add` / `commit` / `push`**，除非用户明确要求。`aether/` 现在是未跟踪状态，保持原样。
7. **不许碰 `kernels/*.cu`**，也不许声称能让性能与 CUDA 一致（§三 已论证数学上不可达）。

---

## 9. 验收标准（做完 P9 这一轮）

- [ ] 15 个硬编码路径的测试脚本全部改成 `HERE` 定位，`grep -rln "X:/DeepInfer-ECS" --include=*.ae .` 只剩 `_archive/` 里的历史探针
- [ ] `run_tests.sh` 默认值改为本机路径，且 `./run_tests.sh`（无参数、无环境变量）能跑完
- [ ] `test_gguf_index.ae` 在 Linux 上 **fail=0**，且断言数不少于 1708
- [ ] 全量回归汇总行贴进 `PORTING_STATUS.md`，写明「Linux 基线：pass=X fail=0」
- [ ] 新增/修改的每处补库都写进 §二 的表

---

## 10. 下一步候选（P9 之后）

`PORTING_STATUS.md` §三 里「可 100% 等价」这档表内的模块已基本做完。剩下的候选是**没有 torch 直接依赖、但还没进 `aether/` 的 Python 模块**（按行数排，实测清单）：

| 行数 | 文件 | 说明 |
|---|---|---|
| 321 | `deepinfer/engine/spec_decode.py` | P6 产出的 Python 生产版；`draft_policy.ae` 已有 Aether 版，这是**接线层**，移植它才算闭环 |
| 275 | `deepinfer/longctx_suite.py` | 长上下文题集生成（纯 CPU：`MK_KEYS` / `TWO_HOP` / VT variants 全在常量里） |
| 214 | `deepinfer/cli/models.py` | 模型清单与解析 |
| 189 | `deepinfer/logger.py` | 日志格式与级别 |
| 156 | `deepinfer/model_probe.py` | 模型元信息探测 |

选哪个由用户定，但**先问**，别自己开新战场。若用户让你继续，优先 `spec_decode.py`（它把 P5–P8 的算法核串成生产路径，收益最直接）。

---

## 11. 一句话开工

```bash
cd ~/DeepInfer-ECS && git log --oneline -1 && sed -n '1,60p' aether/PORTING_STATUS.md
cd aether/moe && aether run test_gguf_index.ae 2>&1 | tail -3   # 先看这 17 个红
```
