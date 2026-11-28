# P3 交接文档：`gguf_index.py` 的 Aether 移植

> **给接手者的第一句话**：反量化这块「最硬的骨头」已经被啃完了。
> `moe/gguf_table.ae`（1690 行）完整复刻了 gguf 的 24 种量化格式 + F32/F16/BF16 解码，
> 26 种格式 × 4 组随机种子 = **104 组逐位一致**，网格解码 7 个类型全部对齐。
> 剩下的 `gguf_index.ae` **只需要纯标准库**（表头解析 + 张量切片），不再有任何数值库阻塞。
>
> 本文所有数字都是**实测值**，不是估计。复现命令见 §4、§5。

- 工作目录：`X:/DeepInfer-ECS/aether`
- Aether CLI：`E:/Aether/bin/aether.exe`（0.2.0），**必须先** `export AETHER_LIB=E:/Aether/assets/lib`
- 蓝本（Python）：`X:/DeepInfer-ECS/deepinfer/moe/gguf_index.py`（436 行）

---

## 1. 任务看板

| Task | 内容 | 状态 | 证据 |
|---|---|---|---|
| #1 | oracle 双反证（确认 Python 侧基准本身可信） | ✅ 完成 | `oracle_gguf_index.py` 与真实库互证 |
| #2 | `gguf_table.ae` 尺寸表 / 类型判定 / f32 舍入 / f16+bf16 / IQ 网格 / 24 种反量化 / 派发 | ✅ 完成 | 1690 行，见 §3 |
| #4 | 反量化逐位验收（26 格式 × 4 seed） | ✅ 完成 | **104/104 OK**，基准已固化入库 |
| **#3** | **`gguf_index.ae`：GGUF 表头解析 + 张量读写 + `inspect_gguf`** | ✅ **完成** | 671 行；蓝本见 §7，验收 1708 条 |
| **#5** | **`test_gguf_index.ae` + 变异测试** | ✅ **完成** | `pass=1708 fail=0`；**5 个变异全部精确命中**（§8） |
| 补 | `test_gguf_table.ae`（把三份基准接进回归） | ✅ **完成** | `pass=959 fail=0`，见 §4.5 |

**P3 已收尾。** 全量回归从 17 脚本 / `pass=10754` 升到 **19 脚本 / `pass=13421 fail=0`**（§5）。

**关键认知**：`gguf_table.ae` 的存在，把原计划里「`gguf_index.py` 是本项目唯一实质性阻塞」这个判断**证伪了**。`PORTING_STATUS.md` 里对应的两处结论已改写（见 §10）。

---

## 2. 为什么是「逐位复刻」而不是「实现等价功能」

三条硬理由，写在 `gguf_table.ae` 文件头 docstring 里，这里复述一遍，避免接手者走回头路：

1. **量化 block 的字节布局是外部契约**。GGUF 文件由 llama.cpp / `gguf-py` 生产，任何一位错位都会让整段权重变成噪声，且不会报错——只会让模型输出变差，排查成本极高。
2. **浮点转换必须位精确**。`f16→f32` 的 NaN payload、`bf16` 的截断（不是四舍五入）、`e8m0`/`ue4m3` 的边界，这些地方「差不多」就是错。
3. **gguf-py 的 `dequantize` 是事实标准**。我们是拿它的输出做基准（`expected_gguf_index.json` 的 `dequantize_direct`），所以必须复刻它，而不是复刻数学定义。

---

## 3. `moe/gguf_table.ae` 结构地图（1690 行 / 71842 字节）

分段（`grep -n "^# ---"` 得到的真实行号）：

```
   55: 尺寸表
  143: 类型判定
  202: float32 舍入
  243: 半精度/bf16 解码
  332: IQ 网格表            ← 最大的常量段（~320 行 hex 字面量）
  653: 查表常量（非网格）
  665: 网格的形状表
  708: 网格解码
  842: 反量化例程
  972: K 系列
 1173: IQ 系列
 1436: TQ / FP4 家族        ← TQ1_0 / TQ2_0 / MXFP4 / NVFP4
 1549: 派发与拼装
```

顶层导出（`import gguf_table as gt` 后可直接用的）：

**类型/尺寸查询**

| 线 | 函数 | 说明 |
|---|---|---|
| 166 | `block_size_of(qtype) -> int` | |
| 173 | `type_size_of(qtype) -> int` | |
| 180 | `qtype_name(qtype) -> str` | 未知名返回 `"UNKNOWN"` 风格 |
| 192 | `is_quantized(qtype) -> bool` | F32/F16/**BF16** 视为未量化 |
| 197 | `is_dequantizable(qtype) -> bool` | 恰 24 项为真 |

**浮点位操作（测试端也会用到）**

| 线 | 函数 |
|---|---|
| 205 | `f32(x) -> float`（舍入到 float32，溢出给 ±inf 而不抛） |
| 223 | `u32_of(f) -> int` |
| 229 | `f_of_u32(u) -> float` |
| 246 | `u16_at(bytes, i) -> int` |
| 251 | `u32_at(bytes, i) -> int` |
| 256 | `f16_to_f32(lo, hi) -> float` |
| 289 | `bf16_to_f32(lo, hi) -> float` |
| 294 | `e8m0_to_fp32(e) -> float` |
| 311 | `ue4m3_to_fp32(x) -> float` |

**网格解码（IQ 系列）**

`grid_delta`(701) / `joined_chunks`(711) / `hex_chars_to_bytes`(723) / `hex_chars_to_ord`(737) / `decode_grid`(755) / `grid_of`(822) / `ksigns`(834)

**24 种反量化例程**（842–1548）

`dq_f32` / `dq_f16` / `dq_bf16` / `_nibbles_lo_then_hi` / `dq_q4_0` / `dq_q4_1` / `dq_q5_0` / `dq_q5_1` / `dq_q8_0` /
`dq_q2_k` / `dq_q3_k` / `q4k_scale_min` / `dq_q4_k` / `dq_q5_k` / `dq_q6_k` /
`dq_iq2_xxs` / `dq_iq2_xs` / `dq_iq2_s` / `dq_iq3_xxs` / `dq_iq3_s` / `dq_iq1_s` / `dq_iq1_m` / `dq_iq4_nl` / `dq_iq4_xs` /
`dq_tq1_0` / `dq_tq2_0` / `dq_mxfp4` / `dq_nvfp4`

**入口**

```aether
def dequantize_block(block: list[int], qtype: int) -> list[float]   # 1585 行，单 block
def dequantize(raw: list[int], qtype: int) -> list[float]           # 1659 行，扁平字节 → 扁平 float
```

`dequantize` 的实现要点（**Task #3 会直接调用它**）：按 `GGML_QUANT_SIZES[qtype]` 取 `(block_size, type_size)`，
校验 `raw.length % type_size == 0`，逐 block 切分调用 `dequantize_block`，最后断言元素数 `== (raw.length // type_size) * block_size`。

**关键常量**

```aether
DEQUANTIZABLE   # 恰 24 项：2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,34,35,39,40,30
PLAIN_TYPES     # [0, 1, 30]  → F32 / F16 / BF16 都算「未量化」
GRID_HEX        # dict[int, list[str]]，每行 64 个 hex 字符
GRID_MAP / GRID_SHAPE
_NONZERO_DELTA  # [19, 29]；GRID_DELTA_VALUE = 0.125
KVALUES_IQ4 / KVALUES_MX / K_SIGNS_HEX(128 字节)
_GRID_CACHE     # 惰性解码缓存，已验证只解一次
```

网格规模（对不上就说明 `GRID_HEX` 抄漏了）：

| qtype | 名称 | 元素数 | grid 形状 | 每行 hex 长 |
|---|---|---|---|---|
| 16 | IQ2_XXS | 2048 | 256×8 | 512 |
| 17 | IQ2_XS | 4096 | 512×8 | 1024 |
| 18 | IQ3_XXS | 1024 | 256×4 | 512 |
| 19 | IQ1_S | 16384 | 2048×8 | 4096 |
| 21 | IQ3_S | 2048 | 512×4 | 1024 |
| 22 | IQ2_S | 8192 | 1024×8 | 2048 |
| 29 | IQ1_M | — | 与 19 **共用** IQ1_S 的网格 | — |

---

## 4. 三份正式基准数据（本轮新建，`moe/` 下）

这三份文件的作用：把「探针里跑通」升级成「可复跑的回归基准」。它们都是纯文本、行式、`|` 分隔。

### 4.1 `expected_gguf_table.txt`（42 行 / 402346 字节）

```
S|<qtype>|<name>|<block_size>|<type_size>|<dequantizable 0|1>          # 34 条
G|<qtype>|<count>|<cols>|<完整网格 float32 小端 hex 串>                 # 7 条 (16/17/18/19/21/22/29)
K|128|<ksigns 的 256 个 hex 字符>                                      # 1 条
```

实测行长度：`S` 13~21 字符；`G` 分别为 16396 / 32780 / 8204 / 131085 / 16396 / 65548 / 131085；`K` 262。

> 注意 `S` 行覆盖全部 **34** 个已知 qtype（含 I8/I16/I32/I64/F64/Q8_K/Q8_1/Q1_0 这些**不可反量化**的），
> 因为 `block_size_of` / `type_size_of` / `qtype_name` 对它们也必须答对。

### 4.2 `expected_gguf_table_float.txt`（558 行 / 11087 字节）

```
f16|<lo>|<hi>|<float32 hex>              # 17 条（含 0x7E00 quiet NaN、0xFFFF、0x7C01 sNaN）
bf16|<lo>|<hi>|<float32 hex>             # 10 条
e8m0|<e>|0|<float32 hex>                 # 256 条（全枚举 e=0..255）
ue4m3|<x>|0|<float32 hex>                # 256 条（全枚举 x=0..255）
f32|<浮点字面量文本>|0|<float32 hex>      # 19 条
```

**`f32` 行第 1 字段是「文本」不是「数值」，测试端要写 `float(parts[1])`**。原因：`1e300` 这类值在基准生成侧
`np.float32(...)` 会 overflow 报警且数值列无法表达「运行时舍入」这一被测行为。改成文本后，Aether 侧
`float(文本)` 在运行时舍入，正好把「运行时舍入 vs 常量折叠」这个差异显式化。

### 4.3 `expected_gguf_table_dequant.txt`（104 行 / 307806 字节）

```
<name>|<seed>|<qtype_value>|<raw_u8 hex>|<期望 float32 小端 hex 串>
```

26 种 × 4 组种子（**17 / 23 / 91 / 131**）= 104 组，全部来自 `expected_gguf_index.json`
的 `dequant[*][*].dequantize_direct.ok`，是逐位基准。此文件**取代**了临时探针用的 `_dq_probe.txt`（前者应删）。

26 种名单：`F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ2_S IQ4_XS IQ1_M TQ1_0 TQ2_0 MXFP4 NVFP4`

### 4.4 复现方法（104 组怎么验）

核心就是「基准 hex ↔ Aether 输出 hex」逐字比对，比较端代码现成（原 `_probe_dq1.ae` 已按 5 字段解析，可直接搬）：

```aether
import gguf_table as gt

def hex_le(v: float) -> str:
    u = gt.u32_of(v)
    return "".join([f"{(u >> 0) & 255:02x}", f"{(u >> 8) & 255:02x}",
                    f"{(u >> 16) & 255:02x}", f"{(u >> 24) & 255:02x}"])

lines = os.read_lines("aether/moe/expected_gguf_table_dequant.txt")
for line in lines:
    parts = line.split("|")
    qtype = int(parts[2])
    raw = hex_to_u8s(parts[3])         # 每 2 个 hex 字符 → 1 个 u8
    expect = parts[4]
    out = gt.dequantize(raw, qtype)
    got = ""
    for v in out:
        got = got + hex_le(v)
    check(parts[0] + "/" + parts[1], got, expect)
```

**⚠️ 数字的边界（历史备注，已消解）**：这 104 组在 `test_gguf_table.ae` 建成前
**不在** §5 的 `pass=10754` 里。现在它们已经接进去了 —— 实测总断言数是
**959**（不是预估的 704），原因见 §4.5。对外汇报现在的正确口径是：
17 脚本 `pass=10754`（P0–P2 基线）+ 2 脚本 `pass=1708+959`（P3）= **19 脚本
`pass=13421 fail=0`**。`10754` 这个数字本身仍然只是 P0–P2 的合计，不要把它和
P3 混在一起说。

### 4.5 `test_gguf_table.ae`（**已完成**，`pass=959 fail=0`）

实测 959 而不是 704，差额来自「一条基准行拆成多条断言」，逐段对账：

| 段 | 基准行 | 拆法 | 断言 |
|---|---|---|---|
| `S` | 34 | name / block_size / type_size / dequantizable 各一条 | 136 |
| `G` | 7 | count / cols / hex 各一条 | 21 |
| `K` | 1 | count / hex 各一条 | 2 |
| `float` | 558 | 一行一断言 | 558 |
| `DQ` | 104 | count / hex 各一条 | 208 |
| `grid_delta` | — | 34 个 qtype 各一条（基准取自 JSON） | 34 |
| | | **合计** | **959** |

写法要点（都已落地）：

- 用 `sys.argv[0]` → `os.dirname(os.path.abspath(...))` 定位基准，不依赖 cwd。
- 入口函数叫 `run_all()`，**不是** `main()`（Aether 会自动调用顶层 `main()`，
  改名会跑两遍、计数翻倍）。
- 结尾 `print(f"---- pass={pass_count} fail={fail_count}")`。
- **`S` 段的 `dequantizable` 用 `gt.DEQUANTIZABLE.contains`（24 项口径）**，
  不是 `gt.is_dequantizable`（26 项，会把 F32/F16 算进来）。这是与
  `test_gguf_index.ae` 必须保持一致的口径，见 §9.3。
- **`DQ` 段的 `raw` 是多块拼接**，不变量是「`type_size` 的整数倍」而不是「等于
  `type_size`」。例：`Q4_0` 的 `type_size=18`、`block_size=32`，基准 2 块 →
  raw 36 字节 → 输出 64 个数。写成 `raw.length != type_size` 会误报 104 条。
- **`f32` 段第 1 字段是文本**，走 `float(parts[1])` 再 `gt.f32()`；实测
  `float("-0.0")` 运行时保得住符号位（`-0.0` 字面量会被常量折叠丢符号）。
- 长 hex 串（`G` 段最长 131072 字符）在 `FAIL` 时只打长度 + 首个不同位置，
  否则日志会被刷爆。
- `hex 串 → u8` 要手写（`binpack` 只有 `hex_of`，没有反向的 `unhex`）。

`grid_delta` 那 34 条是补漏来的：`G` 段只给「有网格的 7 个 qtype」的数值、没有
delta 列，而实现侧对无增量格式返回 `0.0`、基准 JSON 里是 `null`，两侧编码不同，
必须有一条显式断言桥接。已做变异验证（`0.125 → 0.25` → 精确失败 10 条：
2 条 `grid_delta[19]/[29]` + 8 条 `DQ[IQ1_S/*]`/`DQ[IQ1_M/*]`）。
- 四段依次比：`S`（34）/ `G`（7）/ `K`（1）/ `float`（558）/ `dequant`（104）。

---

## 5. 全量回归基线（实测，P3 收尾后复跑）

命令：`cd X:/DeepInfer-ECS/aether && ./run_tests.sh`

```
core/test_attrdict.ae                  ---- pass=43 fail=0
ecs/test_controller.ae                 ---- pass=19 fail=0
ecs/test_controller_trace.ae           ---- pass=102 fail=0
ecs/test_ecs_core.ae                   ---- pass=97 fail=0
ecs/test_transport.ae                  ---- pass=87 fail=0
ecs/test_worker_pool.ae                ---- pass=53 fail=0
engine/test_metrics.ae                 ---- pass=14 fail=0
moe/test_expert_worker_pool.ae         ---- pass=877 fail=0
moe/test_gguf_index.ae                 ---- pass=1708 fail=0     ← P3 新增
moe/test_gguf_split.ae                 ---- pass=156 fail=0
moe/test_gguf_table.ae                 ---- pass=959 fail=0      ← P3 新增
moe/test_layout.ae                     ---- pass=32 fail=0
moe/test_memory_backend.ae             ---- pass=188 fail=0
moe/test_olmoe_spec.ae                 ---- pass=455 fail=0
quantization/test_formats.ae           ---- pass=64 fail=0
quantization/test_pyrepr.ae            ---- pass=33 fail=0
test_environ.ae                        ---- pass=1204 fail=0
test_model_spec.ae                     ---- pass=7126 fail=0
test_qwen2_config.ae                   ---- pass=204 fail=0
==============================================
脚本 19 个，断言合计 pass=13421 fail=0
全部通过
```

**数字对账**：`13421 - 1708 - 959 = 10754`，即 P0–P2 的原有 17 脚本基线一分未动
（`358 + 3066 + 7330 = 10754` 仍然成立）。P3 是纯叠加，没有替换或删改任何旧断言。

**这是一个干净基线。** 交出去的代码如果跑出任何 fail，先确认不是自己引入的。

`run_tests.sh` 的约定（改测试时必须遵守）：
- 用 `find . -name 'test_*.ae'` 自动收集，**自动跳过** `_probe_*` / `oracle_*`。
  新增脚本无需登记，放进去就会被收集（`test_gguf_table.ae` 就是这样进来的）。
- 每个脚本末尾打印 `---- pass=N fail=M`。
- 支持按名字过滤：`./run_tests.sh moe ecs`。

**可复跑的验证工具**（不是测试脚本，不会被 `run_tests.sh` 收集）：
`moe/mutation_check.py` —— §8 变异测试的执行器。改 `gguf_index.ae` 之后应当跑一次：

```bash
cd X:/DeepInfer-ECS/aether
C:/Users/13567/.workbuddy/binaries/python/versions/3.13.12/python.exe moe/mutation_check.py
```

退出码约定：`0` 全过；`2` 基线不干净（不具备判定力）；`3` 还原后字节不一致；
`4` 还原后复跑仍有 fail。

---

## 6. 已声明的结构性偏差（**不许悄悄"修好"**）

这三条是**有意为之**的差异，写进文档是为了让评审者知道「我们知道」，而不是遗漏。

1. **`dequantize()` 的报错文案与真实 gguf 不同。**
   - 真实 gguf：`ValueError: Quantized tensor bytes per row (3) is not a multiple of Q4_0 type size (18)`
   - 我们的：`ValueError: data length 3 is not a multiple of type size 18 for Q4_0`
   - 原因：真实实现是 row-wise，报的是「每行字节数」；我们是扁平输入，报的是「总字节数」。语义等价，文案不同。

2. **入参形状不同：扁平 `list[int]` vs N 维 `np.ndarray`。**
   - 真实 `gguf.dequantize(arr, qtype)` 接收任意 N 维数组，内部 `dequantize_rows` + `__shape_from_bytes` 还原形状。
   - 我们的 `dequantize(raw: list[int], qtype: int) -> list[float]` 只吃一维字节流、吐一维 float。
   - **调用方（`gguf_index.ae`）负责按 `numpy_shape` 自行 reshape**。这是分工，不是缺陷。

3. **不复刻「传 int 不传枚举」时的 `AttributeError`。**
   - 真实：`gguf.dequantize(np.zeros((1,4),np.uint8), 5)` → `AttributeError: 'int' object has no attribute 'name'`
   - 我们的 `qtype` 本来就是 int，不存在枚举，故该路径天然不存在。
   - 另：`Q8_1` 等 8 种未实现类型，我们与真实 gguf 一致地抛 `NotImplementedError`，**文案也对齐**：
     `"Dequantization for Q8_1 is not yet implemented"`。

---

## 7. Task #3 接手说明：`gguf_index.ae`（表头解析）

**这一 Task 不再有数值库依赖。** 需要的只是 `os.read_bytes`（整文件读入内存，已拍板）+ 结构体拆包（用 `binpack` 或手搓 `u16_at`/`u32_at`）+ 调用 `gt.dequantize`。

### 7.1 蓝本行号索引（`deepinfer/moe/gguf_index.py`，436 行）

```
 29: class GGUFError(RuntimeError)
 33: class GGUFTruncatedError(GGUFError)
 37: @dataclass(frozen=True, slots=True) class GGUFTensorInfo
       字段: name / dims / qtype / offset / nbytes
       prop element_count -> math.prod(dims)
       prop block_size / type_size
       prop is_quantized   (F32/F16/BF16 之外为真)
       prop byte_shape     (reversed_dims[:-1] + [last//block*type_size]，**不校验末维整除**)
       prop numpy_shape    (tuple(reversed(dims)))
122: class _HeaderReader   read_exact / u32 / u64 / string / scalar /
                          skip_array_elements / metadata_value(max_array=32)
192: class GGUFIndex.__init__   ← 完整校验链，见 7.2
282: close()   296: __enter__   299: __exit__
302: tensor(name)   308: tensor_names(prefix="")
311: read_raw(tensor, *, count=None, relative_offset=0, copy=False)
348: read_tensor(name)
365: expert_tensor(name, expert_index, *, expert_count=None)
415: inspect_gguf(path)
```

### 7.2 `__init__` 校验链（错误文案必须**逐字**复刻）

```python
magic = reader.read_exact(4)
if magic != b"GGUF":
    raise GGUFError(f"{self.path} is not a GGUF file (magic={magic!r})")
self.version = reader.u32()
if self.version not in (2, 3):
    raise GGUFError(f"unsupported GGUF version {self.version}")
tensor_count = reader.u64(); metadata_count = reader.u64()
...
self.alignment = int(self.metadata.get("general.alignment", 32))
if self.alignment < 1 or self.alignment & (self.alignment - 1):
    raise GGUFError(f"invalid GGUF alignment {self.alignment}")
...
if n_dims < 1 or n_dims > 8:
    raise GGUFError(f"tensor {name!r} has invalid rank {n_dims}")
...
except (ValueError, KeyError) as exc:
    raise GGUFError(f"tensor {name!r} uses unsupported GGML type {qtype_raw}") from exc
...
if elements % block_size:
    raise GGUFError(
        f"tensor {name!r} element count {elements} is not a "
        f"multiple of block size {block_size}")
...
self.data_start = (header_end + self.alignment - 1) // self.alignment * self.alignment
self.tensor_data_bytes = max((t.offset + t.nbytes for t in ...), default=0)
if self.data_start + self.tensor_data_bytes > self.file_size:
    raise GGUFTruncatedError(
        f"{self.path} is incomplete: tensor data needs {required_size} "
        f"bytes but file has only {self.file_size}; resume the download "
        "before attempting to load it")
```

`GGUFTruncatedError` 在 `read_exact` 里的文案：
`f"{self.path} ended while reading GGUF header at offset {self.file.tell()} (wanted {size} bytes, got {len(data)})"`

元数据标量：`_SCALAR_STRUCTS` 覆盖 11 种（u8/i8/u16/i16/u32/i32/f32/bool/u64/i64/f64）；`_GGUF_STRING=8`、`_GGUF_ARRAY=9` 单独走。
`metadata_value` 对 `count > 32` 的数组**跳过元素**，返回 `{"array_element_type": ..., "array_length": ...}`。

### 7.3 30 条 `errors` 用例的逐字文案（验收基准）

数据源：`moe/expected_gguf_index.json` 的 `errors` 段（30 个键）。已确认的文案：

```
"…/bad_magic.gguf is not a GGUF file (magic=b'GGML')"
"unsupported GGUF version 99"
"invalid GGUF alignment 3"
"tensor 'w' has invalid rank 0"
"tensor 'w' element count 100 is not a multiple of block size 32"
"tensor 'w' uses unsupported GGML type 5"
"…/trunc_16.gguf is incomplete: tensor data needs 416 bytes but file has only 400; resume the download before attempting to load it"
FileNotFoundError 的消息就是纯路径
"unknown GGUF metadata value type 99"
"byte range [-1, 288) is outside tensor 'w' (288 bytes)"
"\"GGUF tensor 'nope' was not found in X://DeepInfer-ECS//aether//moe//_fixtures_gguf_index//ok.gguf\""   ← 路径被 norm() 成双斜杠，注意
"expert 3 is outside 'e' (3 experts)"
"'e' stores 3 experts, expected 4"
"expected a 3-D expert tensor for 'e', got (256, 2)"
"unquantized tensor 'bf16' type BF16 is not supported"
```

`errors` 的 30 个键：
`ok_mmap / ok_nommap / bad_magic / bad_version_{0,1,4,99} / bad_align_{0,3,6,100} / bad_rank_{0,9} / not_multiple /`
`bad_qtype_{5,999} / truncated_{1,16,64,4096} / missing_file / bad_metadata_type / metadata_ok /`
`bad_array_element_type / bad_array_element_small / bad_scalar_type / read_raw_bounds / expert_paths / inspect_gguf / unquantized_read`

`inspect_gguf` 的期望样例：
```json
{"path": ".../inspect.gguf", "file_size": 480, "data_start": 160, "tensor_count": 2,
 "tensor_data_bytes": 320, "quantization_types": {"Q4_K": 1, "F32": 1},
 "metadata": {"general.alignment": 32}}
```

### 7.4 必须实现的三个接口（`moe/gguf_split.ae` 已依赖）

```aether
interface GGUFIndexLike:
    prop metadata -> dict[str, any]
    prop version -> int
    prop tensors -> dict[str, any]
    def tensor(name: str) -> any
    def read_tensor(name: str) -> any
    def expert_tensor(name: str, expert_index: int) -> any

interface Closable:
    def close()

interface GGUFIndexFactory:
    def open(path: str, use_mmap: bool) -> GGUFIndexLike
```

**直接复用 `moe/gguf_error.ae`**（27 行，`GGUFError(RuntimeError)` / `GGUFTruncatedError(GGUFError)`），
`gguf_split.ae` 已经 `import gguf_error`，不要再另起一套异常。

**读盘策略已定：整文件读入内存**（`os.read_bytes`），`use_mmap` 形参保留但忽略。这已通过 `AskUserQuestion` 拍板，别再纠结 mmap。

### 7.5 夹具（已就位，勿重新生成）

`moe/_fixtures_gguf_index/` 下 **140 个 `.gguf`**，类别（去重）：
`align / bad_magic / bf16_2d / dq_{26种} / experts / f16_1d / f32_2d / inspect / iq3_s_2d /`
`meta_bad_elem / meta_bad_elem_small / meta_bad_scalar / meta_unknown_type / metadata / multi_mixed /`
`not3d / not_multiple / ok / q4_0_2d / q4_k_3d_experts / q4_k_rank3_swapped / qtype / rank / trunc / unquant / ver`

`.gitignore` 已含 `*.gguf`，夹具**不入库**，需要时用对应 oracle 脚本重新生成。

### 7.6 `oracle_gguf_index.py` 的四条约定（对拍必须照用）

1. `norm(path)` 把 `\` 换成 `/`（所以文案里会出现 `X://DeepInfer-ECS//aether//...` 双斜杠）
2. `f32_hex` 用 `struct.pack("<f", float(np.float32(v))).hex()`
3. `record(call)` 产出 `{"ok": ...}` 或 `{"error": 类名, "message": str(exc)}`
4. `_normed` 递归替换路径分隔符

---

## 8. Task #5：`test_gguf_index.ae` + 变异测试（**已完成**）

- 断言来源：`expected_gguf_index.json` 四段（`sizes` / `tensors`(8 场景) / `dequant`(26×4) / `errors`(30)）。
  **注意 `dequant` 那 104 组与 §4.3 是同一批数据**，Task #5 里再验一次（通过 `read_tensor` 路径），与 `gguf_table` 的直调路径互为交叉验证。
- `tensors` 8 个场景：`f32_2d / f16_1d / bf16_2d / q4_0_2d / q4_k_3d_experts / q4_k_rank3_swapped / multi_mixed / iq3_s_2d`
- 结果：**`pass=1708 fail=0`**（四段无残留 FAIL）。

**变异测试判据（硬性，原文保留）**：故意注入 N 个变异（改对齐方式、改 rank 校验、改 byte_shape 末维逻辑、改报错文案……），
跑测试后**「失败标签集合」必须与预先声明的集合完全相等**。
如果多失败了一条 → 说明测试有隐藏耦合；如果少失败了一条 → 说明该处没有覆盖。两种都算不通过。

**实测 5 个变异全部精确命中**（执行器：`moe/mutation_check.py`，可复跑，常驻保留）：

| ID | 变异 | 结果 | 声明 | 实测 | 判定 |
|---|---|---|---|---|---|
| M1 | `byte_shape` 末维 `// block_size * type_size` → `// type_size` | `pass=1610 fail=98` | 98 | 98 | ✅ |
| M2 | 删掉 `alignment` 的 2 的幂次校验（只留 `< 1`） | `pass=1705 fail=3` | 3 | 3 | ✅ |
| M3 | `rank` 上界 8 → 16 | `pass=1707 fail=1` | 1 | 1 | ✅ |
| M4 | 报错文案 `invalid` → `refused` | `pass=1704 fail=4` | 4 | 4 | ✅ |
| M5 | `data_start` 用 floor 对齐而非 ceil | `pass=1354 fail=354` | 354 | 354 | ✅ |

M5 的 354 条构成（逐项可核）：11 `raw_whole_u8` + 11 `raw_head_u8` + 10
`raw_tail_u8` + 8 `tensors[].data_start` + 1 `inspect.data_start` + 104 `raw_u8`
+ 100 `read_tensor`（104 减 4 条 BF16）+ 104 `dequantize_direct` + 2
`ok_mmap/ok_nommap` + 3 `truncated_1/16/64`。

**两条方法论（写给下一个接手者）**：

1. **声明集合必须从基准 + 夹具字节独立推导，不能从实测反推。** 否则判据退化成
   同义反复。`mutation_check.py` 因此内置了一个**不依赖被测实现**的 GGUF 头部
   解析器（`_parse_header`），用它算真实/floor 两处 `data_start`，再逐段比对
   两处读出的字节区间是否相同。
2. **M5 首轮「多失败 344 条」不是隐藏耦合，是我声明推导不全。** 当时只声明了
   10 条，按字面判据应当判「测试有隐藏耦合」并去删断言 —— 那是错的。修正推导
   后预测 354 = 实测 354。教训：**影响面必须按夹具字节算，只看 `.data_start`
   一条断言是漏的**。

三处「看起来该失败但其实不该」的例外（声明里已显式处理）：BF16 的 `read_tensor`
基准本身是 `NotImplementedError`（不碰字节）；`ok_mmap/ok_nommap` 拼的是
`version|data_start|names` 故必失败；`truncated_4096` 是头部读不全、够不到
`data_start` 故不动。

注入安全机制：唯一锚点替换（`count(old) != 1` 直接抛错）→ `finally` 无条件
回滚 → 还原后字节级一致校验 → 还原后再复跑确认 `pass=1708 fail=0`。

---

## 9. 陷阱清单（本轮踩过并钉死的，按重要性排序）

### 9.1 负零：字面量 vs 运行时（最容易翻车）

- `float("-0.0")` **保留符号位** → `u32_of(...) == 0x80000000` ✅
- `-0.0` **字面量**会被常量折叠成 `+0.0` → `u32_of(-0.0) == 0` ❌
- 测试里凡需要负零，**要么用 `-x` 这种运行时表达式，要么用 `float("-0.0")`**，绝不能写 `-0.0` 字面量。

### 9.2 `float("文本")` 的运行时溢出/下溢语义（实测）

```
float("-0.0")                     → 00000080   (-0.0，保号)
float("1e-46")                    → 00000000   (下溢到零)
float("1.401298464324817e-45")    → 01000000   (最小非规格化数)
float("3.4028234663852886e38")    → ffff7f7f   (FLT_MAX)
float("1e300")                    → 0000807f   (+inf，不抛异常)
float("0.1")                      → cdcccc3d
```

### 9.3 其他已钉死的点

| 坑 | 正确做法 |
|---|---|
| `binpack.pack("<f")` 溢出 | **给 ±inf 不抛**，与 numpy 一致 → `f32()` **不需要** try/except（Python `struct.pack` 反而抛 `OverflowError`） |
| `binpack.unpack_from()` 返回 `list[any]` | 不能直接 `int()`/`float()`，须 `as? float` 窄化，或改用 `binpack.unpack_ints(...)` |
| `e8m0_to_fp32_half` / `ue4m3_to_fp32` | 是 `MXFP4` / `NVFP4` 的 **`@staticmethod`**，不是模块级函数 → `MXFP4.e8m0_to_fp32_half(...)` |
| `e8m0_to_fp32` 边界 | 无 NaN/inf 特判：`bits = where(x<2, 0x00200000<<x, (x-1)<<23)`；e=0→2^-128，e=1→2^-127，e=2→2^-126，e=255→2^127（**不是 inf**） |
| `ue4m3_to_fp32` | exp 4 位（偏置 7）+ man 3 位；`x==0 \|\| x==0x7F` → 0.0；否则 `raw * 0.5` |
| `init_grid` 解码 | `grid_hex` 是**ASCII 十六进制字符**，`np.frombuffer(...,np.uint8)` 拿到的是字符 ord；`(c + 9 if c > 0x40 else c) & 0x0F` |
| 网格打包 | `bits=ceil(log2(len(grid_map)))`；`elems_per_byte=8//bits`；`step=8//elems_per_byte`；`shifts=range(0,8,step)`；`mask=(1<<bits)-1` |
| **块内 scale 位置不统一** | 见下表（最大移植陷阱） |
| Aether list 方法 | 是 `.append()`，**不是** `.push()` |
| Aether 整除 | `ch.length / 2` 要写 `ch.length // 2` |
| 网格解码做了两遍 ASCII 变换 | 路径必须是 `hex_chars_to_ord()`（逐字符 `int(c)` 即 ord）→ `decode_grid()`；不要再 `hex_to_bytes` 后又按字符 `+9` |
| 基准字节序 | 基准是 **float32 小端**；拼 hex 必须 `&255 / >>8 / >>16 / >>24`（不是大端） |
| 测试入口函数名 | 必须 `run_all()`，**不能 `main()`**（Aether 自动调 `main()` → 跑两遍） |
| `enc_str` 窄化顺序 | 必须 **bool → int → float → str → list[int] → list[str] → dict**（泛型不协变） |
| `binpack` 没有 `unhex` | 只提供 `hex_of`（字节→hex）。hex 串→u8 必须自己逐对切：`int(text[i:i+2], 16)` |
| `str.starts_with` 不存在 | 是 `startswith` |
| `dequant` 的 `raw` 是**多块** | 不变量是 `type_size` 的整数倍，不是等于。Q4_0：`type_size=18`/`block_size=32`，2 块 → raw 36 字节 → 输出 64 个数 |
| `dequantizable` 有**两个语义** | 基准口径 = `DEQUANTIZABLE.contains`（24 项，F32/F16 为 false）；`is_dequantizable`（26 项，含 F32/F16）是给 `gguf.dequantize` 直调用用的。测试里永不混用 |
| `dequantizable_names` 排序 | 基准是 `sorted()` 的**字符串**键名，序为 `'10','11',...,'2','20',...`，不是数值序 |
| `inspect_gguf` 的 `data_start` | 在 `errors.inspect_gguf.ok` 层，**不在** `inspect_gguf` 顶层 |

**块内 scale 位置对照表（移植时逐格式核对）：**

| 位置 | 格式 |
|---|---|
| 块**首** | Q4_0 / Q5_0 / Q8_0 / IQ4_NL / IQ4_XS |
| 0..4 字节 | Q2_K ~ Q5_K 的 d/dmin |
| 块**尾** | Q6_K(208) / TQ1_0(52) / TQ2_0(64) |
| 单字节 | MXFP4（e8m0） |
| 4 字节 | NVFP4（ue4m3） |
| **无独立 f16** | IQ1_M（`d` 由 4 个 scale 字的高 4 位拼出） |

---

## 10. `PORTING_STATUS.md` 必须改写的两处

这两处结论已被 `gguf_table.ae` 证伪，**不改会误导下一个接手者**。

**① 第 ~615 行表格末行**（原文）：

```
| `deepinfer/moe/gguf_index.py` | — | ⛔ 依赖 `numpy` + `gguf`（`dequantize` / `GGML_QUANT_SIZES`）——唯一实质性阻塞 |
```

**改为**（建议）：

```
| `deepinfer/moe/gguf_table.ae`（数值层） | 1690 | ✅ 已移植（24 种量化 + F32/F16/BF16，104 组逐位一致） |
| `deepinfer/moe/gguf_index.py`（表头层） | — | ⏳ 待移植（**无阻塞**，纯标准库即可；蓝本见 `HANDOFF_P3.md` §7） |
```

**② 第 618-620 行**（原文）：

```
P1 第二轮十个模块 + P2 的模型描述层**已全部移植完成**。剩下被阻塞的只有
`gguf_index.py`，阻塞是实质性的（张量反量化需要 numpy 与 gguf 库的具体数值
行为，无法用纯标准库复刻）。
```

**改为**（建议）：

```
P1 第二轮十个模块 + P2 的模型描述层**已全部移植完成**。原先判断为「唯一实质性
阻塞」的 `gguf_index.py`，其数值部分（张量反量化）已由 `moe/gguf_table.ae`
以逐位复刻方式解决——24 种 GGML 量化格式 + F32/F16/BF16，26 格式 × 4 seed
共 104 组与 gguf-py 输出逐位一致。剩余的表头解析（`gguf_index.ae`）只需纯标准
库，不再依赖 numpy / gguf 运行时。详见 `aether/HANDOFF_P3.md`。
```

---

## 11. 清理清单（**已执行完毕**）

| 目标 | 处置 | 状态 |
|---|---|---|
| `moe/part_header.ae`（328 行） | 删 —— 内容与 `gguf_table.ae` 第一段（尺寸表）重复 | ✅ 已删 |
| `moe/_dq_probe.txt`（307806 字节） | 删 —— 已被 `expected_gguf_table_dequant.txt` 取代 | ✅ 已删 |
| `moe/_probe_f.ae` / `_probe_f2.ae` | 删 —— 浮点探针，结论已进 §9.1/§9.2 | ✅ 已删 |
| `moe/_probe_tab.ae`（本轮新增） | 删 —— 建 `test_gguf_table.ae` 前的浮点/join 预检探针 | ✅ 已删 |
| `moe/_probe_*.ae` 26 个（bytes/char/char2/dict/dq1/err/gi/gi2/grid/hex/int/json/magic/magic2/meta/module/negzero/split/str…/t1） | 移入 `aether/_archive/probes-dev/` | ✅ 已移（现 64 个 .ae） |
| `moe/_probe_lang.ae` / `moe/_probe_pool*.ae`（12 个） | **保留原位** —— 正文有引用 | ✅ 保留 |
| `moe/_probe_split/`（目录） | **保留** —— 与 `_probe_split.ae` 配套 | ✅ 保留 |
| `E:/Temp/13567/gguf_probe/` | 整个目录删 | ✅ 已删 |
| **`moe/mutation_check.py`** | **必须保留** —— §8 判据的可复跑执行器，不是探针 | ✅ 保留 |
| `moe/test_gguf_table.ae` | **保留** —— 正式测试脚本 | ✅ 已入库 |

清理后复跑 `./run_tests.sh`：**19 脚本 / `pass=13421 fail=0`**，与清理前一致，
确认没有误删被测依赖（`_fixtures_gguf_index/` 与三份基准文件全部在位）。

> `run_tests.sh` 用 `find . -name 'test_*.ae'`，`_probe_*` 本来就被跳过，所以清理不影响回归；
> 但清理能避免下一个接手者误读 `part_header.ae` / `_dq_probe.txt`。

---

## 12. 一句话收尾

**P3 已收尾，无待办。** Task #3 / #5 与补任务全部完成，变异测试 5/5 精确命中，
清理执行完毕，全量回归 **19 脚本 / `pass=13421 fail=0`**。
后续任何改动 `gguf_index.ae` 的人，改完请跑一次 `moe/mutation_check.py` 复验判定力。
跑完 §8 的变异测试，P3 就真正收尾了。
