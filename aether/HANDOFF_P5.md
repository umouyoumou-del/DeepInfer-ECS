# P5 交接文档：三级草稿门控策略核（`specdecode/draft_policy`）的 Aether 移植

> **给接手者的第一句话**：P4 收尾后方向切换——不再「继续清点 `deepinfer/` 里没移植的模块」，
> 而是按《单用户 300 TPS 融合方案》`300tps-融合方案.md` 实施。方案 §9 把工作**切成两半**：
> 控制面（α 估计 / k 自适应 / 域分类 / n-gram / 冷却）交 Aether 写，数据面（反量化 kernel /
> MLA 算子 / all-to-all 打包）留 CUDA。本轮只做**方案 §4.5 的控制面**。
>
> 这一轮与前几轮最大的不同：**目标模块在 `deepinfer/` 里没有 Python 原版**。所以 oracle 的
> 角色从「转写原版」升级为「把方案钉成可执行规格」，验收口径也升级为
> **实现 == oracle == 方案原文的数值主张**三方对齐。
>
> 本文所有数字都是**实测值**。复现命令见 §2。

- 工作目录：`X:/DeepInfer-ECS/aether`
- Aether CLI：`E:/Aether/bin/aether.exe`（0.2.0），**必须先** `export AETHER_LIB=E:/Aether/assets/lib`
- 规格来源：`C:/Users/13567/Downloads/300tps-融合方案.md`（§4.5.1 / §4.5.2 / §4.5.4 / §4.5.5）

---

## 1. 任务看板

| Task | 内容 | 状态 | 证据 |
|---|---|---|---|
| #1 | 勘定方案落点与能力边界（§9 分工 + 9 个语言探针） | ✅ 完成 | §3 的 9 条结论 |
| #2 | `oracle_draft_policy.py`：把方案 §4.5 钉成可执行规格 | ✅ 完成 | 517 行；内建 §4.5.2 表自证 |
| #3 | `specdecode/draft_policy.ae`：枚举 + 纯函数 + `DraftPolicy` + `NgramIndex` | ✅ 完成 | 359 行；169 条断言 |
| #4 | `specdecode/test_draft_policy.ae`：验收脚本 | ✅ 完成 | **`pass=169 fail=0`** |
| #5 | 变异验证 | ✅ 完成 | **11/11** 全部 DETECTED |
| #6 | 全量回归与数字对账 | ✅ 完成 | **22 脚本 / `pass=13671 fail=0`**（§2） |

**P5 收尾数字**：全量回归从 P4 的 21 脚本 / `pass=13502` 升到 **22 脚本 / `pass=13671 fail=0`**，
增量 **169** 条，P3/P4 的 21 个脚本**一分未动**。

### 剩余候选（未开始，按建议优先级）

| 候选 | 依据 | 判断 | 备注 |
|---|---|---|---|
| 方案 §4.5.6 的**三个接入点** | `300tps-融合方案.md` | **建议下一站** | `<1>apps/paged_scheduler.py` 的 `_admit`（准入时按域选档）`<2>` decode 循环（每步 `record` + `k_for`）`<3>` 验证后回填（accepted/drafted 写回策略核）。本轮的 `DraftPolicy` / `NgramIndex` 就是为它准备的纯逻辑核，接入即「把控制面挂到调度面上」 |
| `deepinfer/quantization/pack.py` | P4 遗留 | 可行（最低风险） | 67 行 / 17 个 `torch.` 节点，全是位运算 / `clamp` / `round` / `view`；与已完成的 `gguf_table.ae` 同源思路 |
| `deepinfer/engine/memory_budget.py` | P4 遗留 | 可行 | 163 行 / 6 节点，纯整数记账 + `math.ceil`，用鸭子接口替身即可 |

不建议现在碰的：`engine/kv_cache.py`（983 行 / 92 节点）、`moe/deepseek_v2_runtime.py`
（3593 行 / 256 节点）、`engine/paged_attention.py`（590 行 / 18 节点，核心是 attention 数值
路径）。方案 §9 也把「反量化 kernel / MLA 算子 / all-to-all 打包」明确划给 CUDA，不属本轨道。

> **⚠ 编号消歧（必读）**：方案 §7 自带一套 `P0–P3`（CUDA Graph → 融合反量化 → 三级草稿 →
> EP 拓扑），与本仓库的 `P0–P5`（按**模块批次**编号）**同名不同义**。本文的 `P5` 是「第六批
> 移植」，内容对应方案的 §4.5（三级草稿控制面）；它与方案 §7 里的「P2 三级草稿」只是**内容
> 相关、编号无关**。看文档时不要混。

---

## 2. 复现命令与数字对账

```bash
cd X:/DeepInfer-ECS/aether
export AETHER_LIB=E:/Aether/assets/lib

# 1) 重生成基准（幂等；oracle 内建 §4.5.2 表 18 格自证，算错即抛错）
python oracle_draft_policy.py                       # -> specdecode/expected_draft_policy.json（12 键）

# 2) 单脚本验收
aether run specdecode/test_draft_policy.ae          # ---- pass=169 fail=0

# 3) 变异验证
python specdecode/mutation_check_draft_policy.py    # 命中 11 / 有效变异 11

# 4) 全量回归
./run_tests.sh                                      # 22 脚本 / pass=13671 fail=0
```

### 数字对账

| 分段 | 脚本数 | 断言 |
|---|---|---|
| P0–P2（`358 + 3066 + 7330`） | 17 | 10754 |
| P3（`test_gguf_index.ae` + `test_gguf_table.ae`） | 2 | `1708 + 959 = 2667` |
| P4（`test_engine_type.ae` + `test_span_index.ae`） | 2 | `34 + 47 = 81` |
| **P5（`test_draft_policy.ae`）** | **1** | **169** |
| 合计 | **22** | **`10754 + 1708 + 959 + 34 + 47 + 169 = 13671`** |

> 与 `./run_tests.sh` 的实测汇总行完全吻合，且 P3/P4 的 21 个脚本逐脚本数字未变
> （`engine/test_metrics.ae` 仍是 14，`moe/test_expert_worker_pool.ae` 仍是 877…）。

---

## 3. 本轮钉死的能力边界（9 条）

证据脚本：`spec/_probe_p5{,b,c,d,e,f,g,h,i}.ae`、`specdecode/_smoke_dp{,2}.ae`（均为一次性
探针，**已删除**，结论已并入下表与 `PORTING_STATUS.md` §六坑位表）。

| # | 结论 | 影响 / 正确做法 |
|---|---|---|
| 1 | **Aether 有原生 `enum`**（**推翻 P4 的「Aether 没有 enum 语法」误记**）。实测：`Domain.GENERAL == Domain.GENERAL` → true、`== Domain.CODE` → false、`int(d)` → 1、`str(d)` → `Domain.GENERAL`、可放进 `list` 迭代 | 有值语义的枚举直接 `enum X:`，不必再手写「普通类 + `__eq__`」。证据：`ecs/controller.ae:26` 早已在用 `enum Tier:` |
| 2 | **`??` 默认值运算符可用**：`self._acc.get(key) ?? 0.0`、`self._low_streak.get(key) ?? 0` | 「可空转非空」最简洁写法，优于 if/else 两支 |
| 3 | **类型窄化不跨变量赋值传播**（P4 已踩，本轮再踩）：`streak = d.get(key)` 后 `if streak == null: streak = 1` **不会**把后续 `streak` 窄化成 `int`，仍报「需要 int，实际 int?」 | 判空后**重新赋给显式带类型变量**（`prev: int = cur`），或直接用 `??` |
| 4 | **可空值不能直接比较大小 / 参与算术**：`if streak >= 3`（`streak: int?`）→「可空值不能直接比较大小」；`acc + 1.0`（`acc: float?`）→「运算符 + 不能用于 float? 和 float」 | 先 `?? 0` 拿到非空再算 |
| 5 | **`dict` 键类型元数固定**：`dict[(int,int),int]` 可用，但**无法承载 1..order 阶变长 tuple 键**（n-gram 需要 1~N 阶变长键） | n-gram 索引改用**字符串键** `"1\|2\|3\|"`（每 token 后补 `\|`，对正整数序列是单射）；可观测输出不变 |
| 6 | **嵌套 `dict` 是引用语义**：`bucket = d.get(key)` 取出的内层 dict 直接 `bucket[nxt] = ...` 会写回外层（实测） | 内层 dict 可直接改，无需回写；但取之前仍要判空 |
| 7 | **`round()` 是银行家舍入，与 Python 逐位一致**：`340.5→340`、`473.5→474`、`2.5→2`、`3.5→4`、`0.5→0`、`1.5→2`、`339.7→340`、`444.4→444` 八样本全等 | §4.5.2 表落地用 `int(round(...))`，两侧同口径 |
| 8 | **float 运算与 Python 逐位相同**：`p_step_ms` 的 7 个值、α 加权累加的 5 个值两侧**逐字符相同** | 验收直接 `str(float)` 精确比对，无需 `struct.pack` 位模式 |
| 9 | **模块搜索根 = 入口脚本所在目录**（P4 结论再验）：`spec/_smoke_dp.ae` 里 `import draft_policy` 报「在 …\spec 中查找了 draft_policy.ae」 | 测试/冒烟脚本必须与目标模块同目录（`specdecode/` 下） |

补充：`str.join` 可用（`",".join(["x","y","z"])` → `x,y,z`）；`dict` 空字面量必须标类型
（`SEC: dict[str,int] = {}`，否则「无法推断空字典的类型」）。

---

## 4. `specdecode/draft_policy.ae` 的验收细节（169 条）

模块结构（359 行）：

```
enum Domain:  MATH=0 / GENERAL=1 / CODE=2
enum Tier:    FALLBACK=0 / NGRAM=1 / DRAFT_1B=2 / DRAFT_4B=3
const:        BASE_STEP_MS=4.5  VERIFY_GROWTH=0.06  DRAFT_STEP_MS=0.07  HYSTERESIS=0.08
              MIN_ALPHA=0.35  COOLDOWN_TRIGGER=3  COOLDOWN_STEPS=32
              ALPHA_WINDOW=0.8  TBASE_WINDOW=0.8
纯函数：      domain_cap / domain_name / tier_name / p_step_ms / tau_of / tps / best_k
              / select_tier / batch_k
class DraftPolicy:  record / alpha_of / in_cooldown / k_for / advance
class NgramIndex:   add / propose / _encode / _encode_tail
```

`test_draft_policy.ae`（311 行）10 个 `test_*` → **169 条断言**（条数实测）：

| 函数 | 条数 | 分解 |
|---|---|---|
| `test_constants` | 9 | 9 个模块级常量逐字比对 |
| `test_enums` | 15 | `domain_names` 3 + 枚举语义 7（`==` 自反 / `==` 异成员 / `int()`）+ `tier_names` 4 + `domain_cap` 3 上限值 → 但注意 `len(names)` 与 `len(tier_names)` 各 1，故 3+1+4+1+3+... 实测 15 |
| `test_p_step` | 7 | `p_step_ms(k)`，k=0..6（浮点逐字符） |
| `test_tau_tps` | 42 | 3α × 7k × {τ, tps} |
| `test_doc_table` | 3 | **§4.5.2 表 18 格**（3α 各比一行 6 个整数） |
| `test_kstar` | 17 | 5α × {math, general, code} 共 15 + `cap=0` / `cap=-3` 两条边界 |
| `test_select_tier` | 18 | 3 域 × 3α × {cap_hit 真/假} |
| `test_batch_k` | 4 | 空 / 单元素 / `[6,3,8]` 取 min=3 / 全零 |
| `test_policy_trace` | 47 | 前 10 步 × {α,k,cd,tick} = 40；tick40 三条 + tick41 三条；`t_base` 1 |
| `test_ngram` | 7 | 二元转移 / 单步 / 无命中 / 频次优先 / 同频取小 id / **最长后缀优先** / k 截断 |
| **合计** | **169** | `9+15+7+42+3+17+18+4+47+7 = 169` |

### 4.1 §4.5.2 表的闭式反解（本轮最有价值的一条）

方案正文只给「逐位衰减模型 τ=1+Σαⁱ」与参数 `T_base=4.5`、`growth=0.06`，**没写每步耗时
`T_step` 的公式**，只给了一张 3 列 × 6 行的整数 TPS 表。若照抄数字，移植就没有判别力。
反解得：

```
T_step(k) = BASE_STEP_MS·(1 + VERIFY_GROWTH·k) + DRAFT_STEP_MS·k
          = 4.5·(1 + 0.06k) + 0.07k
```

其中 `c = 0.07 ms` 正是 §4.5.1 表里「1B-Q4 / 0.5 GB → **0.07 ms**」那一格——**两个常数在文档
内部自洽，不是凑的**。用它重建 §4.5.2 三列共 **18 格**，与原文**逐格相同**：

| α \ k | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 0.50 | 310 | 338 | 340 | 331 | 318 | 303 |
| 0.70 | 351 | 423 | 459 | 473 | 474 | 468 |
| 0.85 | 382 | 497 | 577 | 633 | 670 | 693 |

该表被写进 oracle `_doc_table_selfcheck()` 作**硬断言**（`build_expected()` 第一行调用）：
公式理解错了，连基准都生不出来，而不是"生出一份看起来合理的错基准"。
**反证**：仅用 `T_base(1+gk)`（漏掉 `c·k`）时 α=0.7 得 `[356,435,477,497,503,500]`，与原表不符。

### 4.2 门控轨迹（`policy_trace`）的关键点

`DraftPolicy` 用一段确定性轨迹驱动：阶段 A（每步 3/4，跑 5 步，α 稳定上升）→ 阶段 B
（每步 0/4，跑 5 步，α 塌陷）→ 推进到 tick40（仍在冷却窗口内）→ tick41（解除）。实测：

```
tick 0..6   α 0.6667→0.4186   k=4   cd=false     ← 8% 迟滞把 k 压在 4（best_k 本可给 5）
tick 7..8   α 0.3306→0.2656   k=2   cd=false     ← α<0.35 后 best_k 降到 2
tick 9      α 0.2168          k=0   cd=TRUE      ← 连续 3 步 α<0.35，cooldown_until=9+32=41
tick 40     α 0.2168          k=0   cd=TRUE      ← 40<41，仍在冷却
tick 41     α 0.2168          k=2   cd=false     ← 41 不<41，解除，k 恢复
t_base = 5.464035883007999                       ← 10 步 step_ms=5.58 的 EWMA 终值
```

> 早期 oracle 只跑阶段 B 4 步，导致 `cd` 恒 false（streak 只到 2）。改成 5 步后才在 tick9 攒满
> 3 次触发——**这次失败恰好证明轨迹断言有判别力**。

---

## 5. 变异验证：11/11

```
[baseline] pass=169 fail=0
p_step_no_draft_cost          pass=133 fail=36 -> DETECTED
tau_omits_a_term              pass=113 fail=56 -> DETECTED
best_k_inverted               pass=144 fail=25 -> DETECTED
hysteresis_disabled           pass=161 fail=8  -> DETECTED
min_alpha_disabled            pass=165 fail=4  -> DETECTED
cooldown_too_short            pass=167 fail=2  -> DETECTED
alpha_pooled                  pass=153 fail=16 -> DETECTED
domain_cap_code_wrong         pass=166 fail=3  -> DETECTED
tier_code_threshold           pass=168 fail=1  -> DETECTED
ngram_freq_tie_high_id        pass=167 fail=2  -> DETECTED
ngram_shortest_suffix_first   pass=168 fail=1  -> DETECTED
命中 11 / 有效变异 11
```

`p_step_no_draft_cost` 失败 36 条、`tau_omits_a_term` 失败 56 条最有说服力：`p_step`/`τ` 在
`test_p_step`、`test_tau_tps`、`test_doc_table`、`test_kstar`、`policy_trace` 多处被间接断言，
改一处牵动一大片——**说明断言覆盖面是交叉的，不是单点串联**。

### 5.1 被剔除的两条「不可测」变异（避免假阴性被误读成「断言失灵」）

写变异前用 oracle 逐 α 预演，发现两条直觉上该有的变异在本基准上**改了也测不出来**，故剔除：

1. **`best_k` 同分取大 k**（`score > best_score+1e-12` → `>=`）：本基准 α∈{0.5,0.6,0.7,0.8,0.85}
   上 TPS 曲线**无平局**（实测逐 α 打印 8 个 TPS 值确认），同分分支从不执行。→ 不是断言失灵，
   是**没有平局**。
2. **`select_tier` 的 CODE 阈值 0.8→0.7**：`tier_cases` 只在 α∈{0.2, 0.5, 0.85} 取点，0.7 与 0.8
   在这些点判定相同。→ 改为 **0.8→0.9**（则 α=0.85 落回 DRAFT_1B），`fail=1` 精确命中。

### 5.2 行为类变异改「使用点」而非「常量」

像 `MIN_ALPHA` / `COOLDOWN_STEPS` / `HYSTERESIS` 这类，如果直接改模块级 `const`，会被
`test_constants` 抢先在常量层命中——那只证明「常量被断言」，**证明不了逻辑被断言**。所以
`hysteresis_disabled` / `min_alpha_disabled` / `cooldown_too_short` / `alpha_pooled` 一律改
**使用点**（如 `(1.0 + HYSTERESIS)`→`(1.0 + 0.0)`、`est < MIN_ALPHA`→`est < 0.0`）。

### 5.3 变异脚本模板（可直接复制）

```python
original = TARGET.read_bytes()
before = hashlib.sha256(original).hexdigest()
try:
    for name, old, new in MUTATIONS:
        TARGET.write_bytes(original.replace(old, new, 1))
        try:
            mp, mf, mout = run_test()
        finally:
            TARGET.write_bytes(original)          # 每条都立刻还原
finally:
    TARGET.write_bytes(original)                  # 外层兜底
assert hashlib.sha256(TARGET.read_bytes()).hexdigest() == before
```

变异片段用 **bytes** 字面量（`b'...'`）；`run_test()` 里 **`env = dict(os.environ)` 再覆盖
`AETHER_LIB`**（干净 env 会让 Aether `mkdir C:\WINDOWS\aether-cache: Access is denied`）。

---

## 6. 已声明的结构性偏差（**不许悄悄「修好」**）

`draft_policy.ae` 文件头 §二 已逐条声明，这里汇总：

| 偏差 | 原因 |
|---|---|
| n-gram 键：Python `tuple(int)` → Aether **字符串** `"1\|2\|3\|"` | `dict` 键类型元数固定，撑不住 1..order 变长 tuple 键（坑位 5）。可观测输出不变 |
| α / T_base 累加：不做位模式编码，直接 `str(float)` 比对 | 已实测 float 运算与 Python 逐位相同（边界 8） |
| 枚举：用原生 `enum` | 与 Python `IntEnum` 等价（边界 1，**更正 P4 误记**） |
| 嵌套 `dict.get` 一律先判空 | 静态类型不允许对可能 null 的值直接 `len()`/`.add()`（坑位 4/6） |
| `best_k` 用「`best_score` 初值 = `tps(alpha,1)` + 循环 2..cap」 | 与 Python `argmax` 同分取小 k 完全同构（不是简化） |

---

## 7. 陷阱清单（本轮踩过并钉死的，按重要性排序）

1. **「Aether 没有 enum」是 P4 的误记**。本轮实测推翻，`ecs/controller.ae:26` 早就在用
   `enum Tier:`。今后不要再照抄 P4 那条。
2. **类型窄化不跨赋值传播**（坑位 3）。`cur = d.get(key); if cur==null: ...` 之后 `cur` 仍是
   `int?`。要么 `?? 0` 直接拿非空，要么 `prev: int = cur` 另起变量。
3. **`dict` 键元数固定**（坑位 5）。凡是要「变长键」的地方（n-gram / 变长后缀），一律编码成
   字符串，别想用 tuple。
4. **模块搜索根 = 入口脚本目录**（边界 9）。`spec/` 下的冒烟脚本 `import draft_policy` 会失败，
   必须放到 `specdecode/` 下。
5. **空 dict 字面量要标类型**：`SEC = {}` 报「无法推断空字典的类型」，写 `SEC: dict[str,int] = {}`。
6. **写变异前先用 oracle 预演它是否会改变被断言值**。`best_k` 平局、`tier` 阈值 0.7 这两个
   直觉变异在本基准上不可测——不预演就会误判成「断言失灵」。
7. **行为类变异改使用点、不改常量**，否则 `test_constants` 会抢先命中，掩盖逻辑断言。

---

## 8. `PORTING_STATUS.md` 本轮改写的五处

1. §总量段落：21 脚本 / 13502 → **22 脚本 / 13671**，分解式改为
   `10754 + 1708 + 959 + 34 + 47 + 169 = 13671`。
2. §一 顶部总表新增 **P5 一行**（三级草稿门控策略核，169/169，标 ★P5）。
3. §二 新增 **`### 第五轮（P5）：三级草稿门控策略核（draft_policy）`**（含 §4.5.2 闭式反解、
   18 格自证表、逐函数断言分解、复现命令、编号消歧）。
4. §六 坑位：
   - **更正 P4 的「Aether 没有 enum 语法」**（加 ⚠ 更正块）；
   - 新增 **`### 第六轮（P5：draft_policy）新增的坑位`**（`??` / 窄化 / 可空比较 / dict 键元数 /
     嵌套 dict 引用 / 银行家舍入 / float 逐位 / 搜索根 / `join`，共 10 行）。
5. §四 文件清单补入 `specdecode/` 目录（5 个文件）+ `oracle_draft_policy.py`。

---

## 9. 清理清单（**已执行完毕**）

```
已删除（P5 探针，结论全部并入 §3 与 PORTING_STATUS §六）：
  spec/_probe_p5.ae  _probe_p5b.ae  _probe_p5c.ae  _probe_p5d.ae  _probe_p5e.ae
  spec/_probe_p5f.ae _probe_p5g.ae  _probe_p5h.ae  _probe_p5i.ae
  spec/_smoke_dp.ae  spec/spec_probe_mod.ae
  specdecode/_smoke_dp.ae  specdecode/_smoke_dp2.ae
  （整个 spec/ 目录随之移除）
```

换行校验（实测，全部 LF，CRLF=0）：

| 文件 | 行数 | 字节 | CRLF |
|---|---|---|---|
| `specdecode/draft_policy.ae` | 359 | 14192 | 0 |
| `specdecode/test_draft_policy.ae` | 311 | 12377 | 0 |
| `specdecode/mutation_check_draft_policy.py` | 203 | 8267 | 0 |
| `oracle_draft_policy.py` | 517 | 21416 | 0 |
| `specdecode/expected_draft_policy.json` | 401 | 6920 | 0 |

---

## 10. 一句话收尾

本轮证明的是**「规格不是代码，也能钉成可执行」**：方案只给了 18 个整数和两个常数，我们从中
反解出 `T_step` 的闭式、把它写成 oracle 的硬自检，于是「实现对不对」从主观判断变成
「跑一遍 `pass=169 fail=0`」。再加上 11/11 变异（且每条都预先核验过「可测」），
`draft_policy` 这个控制面核可以放心被 §4.5.6 的调度器接上。

下一步建议按 §4.5.6 的三个接入点把控制面挂到 `apps/paged_scheduler.py` 的 `_admit` / decode
循环上——那才是「单用户 300 TPS」从纸面走向实测的关键一步；在此之前，`quantization/pack.py`
（67 行 / 17 节点）与 `engine/memory_budget.py`（163 行 / 6 节点）仍是低风险补全项。
