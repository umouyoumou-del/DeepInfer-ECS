# P4 交接文档：`engine_type` + `span_index` 的 Aether 移植

> **给接手者的第一句话**：P3 收尾时 `PORTING_STATUS.md` 表格里的既定项**已全部 ✅**，
> 所以 P4 不是「继续做完清单」，而是**自行勘定新范围**。这一轮把流程本身也验证了一遍：
> 用「AST `torch.` 节点数 + 行数」筛出两个零张量模块，跑完了「基准先行 → 移植 →
> 回归 → 变异验证 → 数字对账」全链路。
>
> 本文所有数字都是**实测值**。复现命令见 §2。

- 工作目录：`X:/DeepInfer-ECS/aether`
- Aether CLI：`E:/Aether/bin/aether.exe`（0.2.0），**必须先** `export AETHER_LIB=E:/Aether/assets/lib`
- 蓝本（Python）：
  - `X:/DeepInfer-ECS/deepinfer/engine/engine_type.py`（17 行）
  - `X:/DeepInfer-ECS/deepinfer/moe/span_index.py`（138 行）

---

## 1. 任务看板

| Task | 内容 | 状态 | 证据 |
|---|---|---|---|
| #1 | 发布 P4 任务看板与能力边界文档（本文） | ✅ 完成 | 本文件 |
| #2 | `engine/engine_type.ae`：3 成员枚举 + `zero_overhead` 属性 + 按值/按名查表 | ✅ 完成 | 90 行；34 条断言 |
| #3 | `moe/span_index.ae`：切分 / 倒排 / 打分 / `search` / 上下文装配 | ✅ 完成 | 199 行；47 条断言 |
| #4 | 全量回归与数字对账 | ✅ 完成 | **21 脚本 / `pass=13502 fail=0`**（§2） |
| #5 | 变异验证 | ✅ 完成 | `engine_type` **5/5**、`span_index` **8/8** 全部 DETECTED |

**P4 收尾数字**：全量回归从 P3 的 19 脚本 / `pass=13421` 升到 **21 脚本 / `pass=13502 fail=0`**，
增量 `34 + 47 = 81` 条，P3 的 19 个脚本**一分未动**。

### 剩余候选（未开始，按建议优先级）

| 蓝本 | 行数 | `torch.` 节点 | 判断 | 备注 |
|---|---|---|---|---|
| `deepinfer/quantization/pack.py` | 67 | 17 | **建议下一站** | 17 个节点全是位运算 / `clamp` / `round` / `view`，无 kernel；`[out,in]` 的 int4 nibble 打包可逐位复刻，与已完成的 `gguf_table.ae` 同源思路 |
| `deepinfer/engine/memory_budget.py` | 163 | 6 | 可行 | 6 个节点分两类：`torch.nn.Module.parameters()/buffers()`（用鸭子接口替身）、`torch.device()` + `torch.cuda.get_device_properties/mem_get_info`（用注入桩给固定快照）。纯整数记账 + `math.ceil`，逻辑完全可复刻 |
| `deepinfer/config.py` | 250 | 1 | 可行但有工作量 | 依赖 `deepinfer.envs`（已移植为 `environ.ae`）、`engine_type`（本轮已完成）、`model_config_loader.load_model_config`（未移植）。`pickle` 的 `__getstate__` 需声明偏差 |
| `deepinfer/hugging_face/config.py` | 373 | 0 | 可行但**缺夹具** | 依赖 `deepinfer.AttrDict`（已移植）、`model_executor.models.ModelRegistry`（未移植）。需要先手工合成 deepseek_v41 的 `config.json` + `tokenizer.json` 夹具 |

不建议现在碰的：`engine/kv_cache.py`（983 行 / 92 节点）、`moe/deepseek_v2_runtime.py`
（3593 行 / 256 节点）、`engine/paged_attention.py`（590 行 / 18 节点，但核心是
attention 数值路径）。它们属于 §「不可等价」那一档，见 `PORTING_STATUS.md` §三。

---

## 2. 复现命令与数字对账

```bash
cd X:/DeepInfer-ECS/aether
export AETHER_LIB=E:/Aether/assets/lib

# 1) 重生成基准（幂等；两个 oracle 都不需要 torch 真身）
python oracle_engine_type.py          # -> expected_engine_type.json（16 键）
python oracle_span_index.py           # -> moe/expected_span_index.json（24 键）

# 2) 单脚本验收
aether run engine/test_engine_type.ae     # ---- pass=34 fail=0
aether run moe/test_span_index.ae         # ---- pass=47 fail=0

# 3) 变异验证
python engine/mutation_check_engine_type.py    # 命中 5 / 有效变异 5
python moe/mutation_check_span_index.py        # 命中 8 / 有效变异 8

# 4) 全量回归
./run_tests.sh                                  # 21 脚本 / pass=13502 fail=0
```

### 数字对账

| 分段 | 脚本数 | 断言 |
|---|---|---|
| P0–P2（`358 + 3066 + 7330`） | 17 | 10754 |
| P3（`test_gguf_index.ae` + `test_gguf_table.ae`） | 2 | `1708 + 959 = 2667` |
| **P4（`test_engine_type.ae` + `test_span_index.ae`）** | **2** | **`34 + 47 = 81`** |
| 合计 | **21** | **`10754 + 1708 + 959 + 34 + 47 = 13502`** |

> 与 `./run_tests.sh` 的实测汇总行完全吻合，且 P3 的 19 个脚本逐脚本数字未变
> （`engine/test_metrics.ae` 仍是 14，`moe/test_expert_worker_pool.ae` 仍是 877…）。

---

## 3. 本轮钉死的能力边界（12 条）

证据脚本：`engine/_probe_enum*.ae`、`engine/_probe_float.ae`、`moe/_probe_slice.ae`
（均为一次性探针，**已删除**，结论已并入下表与 `PORTING_STATUS.md` §五）。

| # | 结论 | 影响 / 正确做法 |
|---|---|---|
| 1 | **没有 enum 语法，也没有 `static let`**。类体内 `static let NORMAL: int = 0` 报「类型声明中只能包含字段、方法和属性，但遇到了 标识符 'static'」。`static def` **可用** | 枚举只能写成「普通类 + 模块级 `const` 实例」 |
| 2 | **类默认 `==` 是引用相等**：`EngineType("NORMAL", 0) == NORMAL` 为 `false` | 有值语义的类（枚举、dataclass 替身）**必须显式写 `__eq__`**。范本：`ecs/controller.ae:53` |
| 3 | **静态类型直接拒绝 `EngineType == int`**（编译期「不能比较 EngineType 和 int」），**比 Python 更严格** | Python 的 `e == 0 → False` 这条**写不出来**，只能在文件头声明差异；测试改为断言 `twin == NORMAL` 与 `NORMAL == PROMPT` 均为 false |
| 4 | **`as?` 用在非可空的值类型上触发编译器 bug**：`NORMAL as? EngineType` → 「内部错误：生成的 Go 代码无法编译」+ `cannot convert NORMAL (variable of type *EngineType) to type EngineType` | 判「是不是某个值类型」**不要用 `as?`**；`as?` 只对对象/可空类型用 |
| 5 | **没有 `hash()`**（「Aether 不提供 hash()；字典和集合会自动处理哈希」） | 不能断言 `hash(a) == hash(b)`；改断言 `a == b` + 同一性（`by_value` 返回模块级 `const`，`is` 语义等价） |
| 6 | **私有成员（`_foo`）跨模块不可见**：`idx._lengths` 报「'_lengths' 是私有成员，只能在模块 span_index 中访问」（Python 只是弱私有） | 测试要读内部状态时，**实现侧补只读接缝** `length_for_test` / `postings_for_test`（沿用 `model_spec.ae` 的 `dtype_for_test` 约定） |
| 7 | **`.get()` 取出的 `set` 再改，必须先判空**：`bucket = d.get(k); bucket.add(x)` 报「值可能为 null，不能直接调用 .add()」；**类型窄化不跨赋值传播**，所以「先赋给局部变量再判」也不行 | 写成两支：`if existing == null: 新建 fresh 并写回 dict; else: existing.add(x)` |
| 8 | **`sorted` 的 tuple key 可精确复刻 Python**：`key=s => (0.0 - s[0], s[1])` ≡ `key=lambda it: (-it[0], it[1])` | `search` 的排序 1:1 照搬。**注意不要写多余的 `as float` / `as int`**，会触发「多余的转换」警告 |
| 9 | `list` 切片 `xs[a:b]` **可用**；`set` 可迭代、`len(set)` 可用（**无 `set.len()`**）；定长元组 `(int, float)` 可作返回类型与 `list` 元素 | `token_ids[start:stop]`、`list[(int, float)]` 均可直接写 |
| 10 | **浮点 `str()` 两边逐字一致**：实测 `1/3`、`2/3`、`1/7`、`3/8`、`5/4`、`0/1`、`128/3`、`1/128` 共 8 样本，输出完全相同（`0.3333333333333333` … `0.0078125`） | `score` 直接用 `str(score)` 编码比对即可，**无需 `struct.pack` 位模式**（对比：`ecs_core` 的 double 仍需要位模式） |
| 11 | **顶层 `run_all()` 不会自动执行**（与「顶层 `main()` 会被自动调用」是不同机制） | 每个测试/探针脚本末尾**必须显式写 `run_all()`**，否则输出为空、退出码 0（极易误判为「通过」） |
| 12 | **变异测试脚本必须用二进制读写**：Python 文本模式写回会把 LF 转 CRLF，污染源文件（本仓库统一 LF） | 一律 `read_bytes` / `write_bytes`，并在结束时校验 sha256 |

### 补充：跨目录 import 的真实规则（本轮修正了旧文档）

旧文档写「`import` 只能找同目录或 `AETHER_LIB` 里的模块，跨目录不行」——**这条是错的**，实测：

- 模块搜索根 = **入口脚本所在目录**。根目录入口脚本可 `import engine.metrics` / `import moe.span_index`；
- **入口在子目录就回不到根目录模块**（会去找 `<子目录>\<名字>.ae`）；
- `AETHER_LIB` **只认单路径**（`;`、`:` 追加均无效）；`import ..rootmod` 是**语法错误**（「模块名需要一个名字，但遇到了 '.'」）；
- **传递导入能回看到根**：根目录入口 → 子模块 → 子模块内再 `import rootmod` 成功。

### 补充：oracle 侧两个坑（不在 Aether 一侧，但同样会浪费半天）

- **dataclass exec 需要模块注册**：源码含 `from __future__ import annotations` 时，`@dataclass`
  解析注解要回查 `sys.modules[cls.__module__]`，未注册会报
  `AttributeError: 'NoneType' object has no attribute '__dict__'`（`dataclasses.py:757`）。
  → `oracle_span_index.py` 里必须写 `sys.modules["deepinfer.moe.span_index"] = _mod`（代码内有注释说明）。
- **subprocess 不能只传干净 env**：`env={"AETHER_LIB":..., "PATH":...}` 会导致
  `mkdir C:\WINDOWS\aether-cache: Access is denied`。必须 `env = dict(os.environ)` 再覆盖 `AETHER_LIB`。

---

## 4. 两个模块的验收细节

### 4.1 `engine/engine_type.ae`（90 行 / 3896 字节）

Python 侧是标准 `enum.Enum`，可观测面比「三个常量」宽得多。基准抓了 16 个键：

```
members（3 成员 × name/value/str/repr/zero_overhead）  order
value_of_0 / value_of_1 / value_of_2                   invalid_value
name_of_prompt / missing_name                          eq_normal_int_false / eq_prompt_int_false / eq_self_true
identity_1 / identity_2                                in_tuple_normal / in_tuple_prompt / hash_stable
```

实测基准值（`expected_engine_type.json`）：

| 键 | 值 |
|---|---|
| `str(NORMAL)` | `EngineType.NORMAL` |
| `repr(NORMAL)` | `<EngineType.NORMAL: 0>` |
| `invalid_value` | `ValueError: 5 is not a valid EngineType` |
| `missing_name` | `KeyError: 'NOPE'`（**含一层引号**） |
| `eq_normal_int_false` / `eq_prompt_int_false` | `false` / `false`（两个方向） |
| `identity_1` | `true`（`EngineType(1) is PROMPT`） |
| `in_tuple_prompt` | `false` |
| `order` | `["NORMAL","PROMPT","COMPLETION"]` |

> **`KeyError` 文案差异要留心**：Python `str(KeyError("NOPE"))` = `"'NOPE'"`（自带引号）；
> Aether `str(KeyError("'NOPE'"))` = `'NOPE'`。→ 实现里必须把引号**显式写进消息**，否则差两个字符。

`test_engine_type.ae`（177 行）9 个 `test_*` 函数 → 34 条断言（条数为「`check(` 调用数 × 循环次数」实测）：

| 函数 | 条数 | 覆盖 |
|---|---|---|
| `test_members` | 16 | `members.length` 1 + 3 成员 × 5 字段（name/value/str/repr/zero_overhead）= 15 |
| `test_order` | 4 | `order.length` 1 + `order[0..2]` 3 |
| `test_lookup_by_value` | 3 | `by_value(0/1/2)` |
| `test_invalid_value` | 1 | `ValueError` 文案逐字 |
| `test_lookup_by_name` | 2 | `by_name('PROMPT')` + `KeyError` 文案 |
| `test_equality` | 3 | 自反、跨实例值相等、异成员不等 |
| `test_identity` | 2 | `by_value(1) == PROMPT`、`by_value(2) == COMPLETION` |
| `test_membership` | 2 | `in` 元组成员判定 |
| `test_hash` | 1 | 同一性等价替代（见坑位 5） |
| **合计** | **34** | `16+4+3+1+2+3+2+2+1 = 34` |

### 4.2 `moe/span_index.ae`（199 行 / 7632 字节）

原模块 docstring 的立意值得保留（已逐字抄进 `.ae` 文件头）：**检索不能直接搬回 KV 块**——
缓存块带着它被计算时的绝对位置，把位置 900,000 的段落拷到位置 4,000 的上下文里在 RoPE 下
数值是错的；能搬的是**文本**，KV 必须在装配后的位置重算。所以形状是：
定长切分 → 按 token 重叠打分 → `sink + 检索段 + 最近窗口` 拼成新上下文，顺序连续排布。
打点是 token 重叠而非 embedding，故**不依赖任何模型**，可精确测试。

基准 24 个键：`add_exact` / `add_remainder` / `add_oversize` / `add_empty` / `add_one` /
`add_zero_span_size` / `add_neg_span_size` / `two_docs` / `internal_lengths` /
`internal_postings` / `search_1_2_top4|top1|top2` / `search_top0` / `search_topneg` /
`search_empty_query` / `search_no_hit` / `search_normalized` / `search_normalized2` /
`search_filter_zero` / `assemble` / `assemble_empty` / `assemble_from_index` /
`assemble_from_index_nohit`。

几处**必须靠基准才能钉住**的语义：

| 键 | 值 | 说明 |
|---|---|---|
| `search_1_2_top4` | `[[3,"1.0"],[4,"1.0"],[0,"0.5"]]` | 同分时按 `span_id` **升序**（Python `(-score, span_id)`） |
| `search_normalized2` | `[[1,"1.0"],[0,"0.125"]]` | 短 span 全中（2/2=1.0）胜过长 span 中 1（1/8=0.125）——长度归一的方向性 |
| `search_filter_zero` | `[[5,"1.0"],[2,"0.5"],[0,"0.25"]]` | 0 分项被排除 |
| `internal_lengths` | `{"0":4,"1":4,"2":2,"3":2,"4":2,"5":1}` | 跨度长度快照 |
| `internal_postings` | `{"1":[0,3],"2":[0,4],"3":[0,5],"4":[0],"5":[1],…}` | 倒排（**去重后**写入，值按插入顺序） |
| `assemble` | tokens `[1,2,10,11,20,30,31,32]`，prov `["sink:-1","sink:-1","retrieved:0","retrieved:0","retrieved:1","recent:-1","recent:-1","recent:-1"]` | 三段拼接 + provenance 三态 + positions 从 0 递增 |

`test_span_index.ae`（319 行）7 个 `test_*` → 47 条断言（条数是「`check(` 调用数 × 循环次数」的实测值）：

| 函数 | 条数 | 分解 |
|---|---|---|
| `test_add_document` | 11 | `add_exact` 3 + `add_remainder` 2 + `add_oversize` 2 + `add_empty` 2 + `add_one` 2 |
| `test_add_document_errors` | 2 | `span_size=0` / `span_size=-3` 各一条文案断言 |
| `test_two_docs` | 2 | 两次 `add_document` 返回的 id 列表 |
| `test_internal_state` | 16 | `internal_lengths` **6 键** + `internal_postings` **10 键**（循环展开） |
| `test_search` | 10 | `top4/top1/top2/top0/topneg/empty_query/no_hit` 共 7 + `normalized` / `normalized2` / `filter_zero` 共 3 |
| `test_assemble` | 2 | 非空拼装 + 全空拼装 |
| `test_assemble_from_index` | 4 | 命中 ×（ranked + context）+ 无命中 ×（ranked + context） |
| **合计** | **47** | `11+2+2+16+10+2+4 = 47` |

> `test_internal_state` 那 16 条是本轮**追加**的（原因见 §5.2 第 1 条）：最初 31 条断言时
> 「`_lengths` 记成 1」这个变异 MISSED，加固后升到 47 条、该变异 `fail=5`。

---

## 5. 变异验证（含两条「等价变异」的判定）

### 5.1 `engine_type`：5/5

```
[baseline] pass=34 fail=0
zero_overhead_drops_completion      pass=33 fail=1  -> DETECTED
str_prefix_missing_dot              pass=27 fail=7  -> DETECTED
repr_missing_close                  pass=31 fail=3  -> DETECTED
value_error_message_changed         pass=33 fail=1  -> DETECTED
eq_always_true                      pass=32 fail=2  -> DETECTED
```
`str_prefix_missing_dot` 失败 7 条最有说服力：`str()` 在 `members[i].str`（3）+ `by_value`（3）
+ `by_name`（1）三处被断言，改一处前缀，7 条同时报——**说明断言覆盖面是交叉的**，不是单点串联。

### 5.2 `span_index`：8/8

```
[baseline] pass=47 fail=0
score_no_normalization          pass=39 fail=8  -> DETECTED
tie_break_descending            pass=42 fail=5  -> DETECTED
error_message_changed           pass=45 fail=2  -> DETECTED
provenance_sink_index           pass=44 fail=3  -> DETECTED
top_k_off_by_one                pass=43 fail=4  -> DETECTED
assemble_sink_token_offset      pass=44 fail=3  -> DETECTED
positions_start_at_one          pass=44 fail=3  -> DETECTED
span_length_recorded_as_one     pass=42 fail=5  -> DETECTED
```

判定过程中遇到两条**看起来像断言失灵、其实是等价变异**的情况，必须写清楚，否则后续会有人
误以为「这个断言是空的」：

1. **`_lengths` 是只写不读的死状态**。`grep -n "_lengths" deepinfer/moe/span_index.py`
   只命中 `__init__` 与 `add_document` 两处**写入**，没有任何读取点。所以「记成 1」对
   Python 行为无影响——不是断言失灵，是源码本身的死状态。
   **处理方式：不降低标准，而是提高保真度**——oracle 增导出 `internal_lengths` /
   `internal_postings`，测试加 `test_internal_state`（12 条），把内部状态逐项锁死。
   加固后该变异 `fail=5`，断言数 31 → 47。
2. **`if score > 0.0` 是死代码**。候选集只来自命中 query token 的 span，故 `hits ≥ 1`、
   `score` 恒 > 0，Python 侧也从不触发该分支。移植保留同语义，**不纳入变异测试**
   （改它等价于改注释）。

另有一条**被替换掉**的变异：`assemble_order_swap` 让编译失败（`for span in []` 报
「请写出类型，例如 `xs: list[int] = []`」）。编译失败虽也算「被发现」，但**证明不了断言
判别力**，故换成语义合法且可编译的 `assemble_sink_token_offset`（`tokens.append(token + 1000)`），
得到精确 `fail=3`。

> 经验：写变异时**一定要让变异后的代码能编译**。编译失败的「DETECTED」是假阳性。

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
assert hashlib.sha256(TARGET.read_bytes()).hexdigest() == before   # 结束校验
```
变异片段用 **bytes** 字面量（`b'...'`），避免任何编码/换行层面的意外。

---

## 6. 已声明的结构性偏差（**不许悄悄「修好」**）

两个 `.ae` 文件头都写了差异清单，这里汇总，避免有人把它们当 bug 修掉：

| 模块 | 偏差 | 原因 |
|---|---|---|
| `engine_type` | `EngineType(1)` → `by_value(1)`；`EngineType['X']` → `by_name('X')` | Aether 无法重载「构造调用」与下标 |
| `engine_type` | `e == 0` 无法表达 | 静态类型编译期拒绝跨类型比较（比 Python 更严格，写不出返回 False 的等价式） |
| `engine_type` | 每个 `const` 在模块加载时构造一次 | 与 Python 成员的 identity 缓存语义一致，`by_value(1)` 返回同一实例 |
| `span_index` | `@dataclass` → 普通类 + 显式 `__init__` | Aether 无 dataclass 装饰器；字段顺序/默认值语义一致（`SpanIndex()` 无参可建） |
| `span_index` | keyword-only（`*`）→ 普通默认参数 | 语言不支持；测试侧一律按位置传参 |
| `span_index` | `__len__` → 显式方法 `length()` | 不依赖 `len()` 内建是否走 `__len__` |
| `span_index` | `setdefault(...).add(...)` → 「取或建 → add」两支 | 见坑位 7（`.get()` 返回值可能为 null） |
| `span_index` | 新增 `length_for_test` / `postings_for_test` | 私有成员跨模块不可见（坑位 6），仅供测试读取，不改变行为 |

---

## 7. 陷阱清单（本轮踩过并钉死的，按重要性排序）

1. **顶层 `run_all()` 不自动执行**。探针脚本写完直接跑会得到「空输出 + 退出码 0」，
   很容易误判成「通过」。所有脚本必须显式 `run_all()`。
2. **变异脚本的文本模式写回会污染换行**。本轮实测把 `moe/span_index.ae` 写成了 190 行
   全 CRLF（7243 → 7433 字节）。已用 `b.replace(b'\r\n', b'\n')` 还原，并改为二进制 I/O。
   **恢复任何源文件前先记 sha256，恢复后必须再校验。**
3. **`as?` + 值类型 = 编译器内部错误**（坑位 4）。报错文案是「内部错误：生成的 Go 代码
   无法编译」，看起来像环境问题，实际是语言限制。
4. **`subprocess` 的干净 env 会让 Aether 建缓存失败**（`Access is denied`）。永远从
   `dict(os.environ)` 起手。
5. **`KeyError` / `ValueError` 的文案要按 `str(exception)` 逐字比**，不是按「有异常」比。
   Python `KeyError` 自带一层引号，Aether 不会帮你加。
6. **`@dataclass` + `from __future__ import annotations` 的 oracle 必须先注册 `sys.modules`**。
7. **`sorted` 的 key 不要画蛇添足加 `as float` / `as int`**，会触发「多余的转换」警告。
8. **写变异前先确认变异后能编译**；编译失败的 DETECTED 不算判别力。

---

## 8. `PORTING_STATUS.md` 本轮改写的六处

1. §总量段落：19 脚本 / 13421 → **21 脚本 / 13502**，分解式改为 `10754 + 1708 + 959 + 34 + 47 = 13502`。
2. §二 新增 **`### 第四轮（P4）：引擎枚举 + 文本跨度索引`**（含 P4 产物清单与复现命令）。
3. §二 新增 **`### 第五轮（P4：engine_type / span_index）新增的坑位`**（12 行表格）。
4. §三 待移植表新增 `engine_type.py` / `span_index.py` 两行（均 ✅）。
5. §四 文件清单补入 P4 的 10 个文件。
6. **修正一条既有错误陈述**：原文「`import` 只能找同目录或 `AETHER_LIB` 里的模块，跨目录不行」
   → 改写为「搜索根是**入口脚本所在目录**」「`AETHER_LIB` 只认单路径、`import ..x` 是语法错误」
   「传递导入能回看到根」三行（详见 §3 补充）。

---

## 9. 清理清单（**已执行完毕**）

```
已删除：engine/_probe_enum_p4.ae
        engine/_probe_enum2.ae
        engine/_probe_float.ae
        moe/_probe_slice.ae
```
结论全部并入 `PORTING_STATUS.md` §五坑位表与本文 §3，无需复跑。

换行校验（实测，全部 LF）：

| 文件 | 行数 | 字节 | CRLF |
|---|---|---|---|
| `engine/engine_type.ae` | 90 | 3896 | 0 |
| `engine/test_engine_type.ae` | 177 | 6518 | 0 |
| `moe/span_index.ae` | 199 | 7632 | 0 |
| `moe/test_span_index.ae` | 319 | 11081 | 0 |

---

## 10. 一句话收尾

`engine_type` 用来**验证流程**（18 行、零依赖，最小可行闭环：34 条断言 + 5/5 变异）；
`span_index` 用来**验证方法**（138 行、有真实的排序/归一/去重语义，47 条断言 + 8/8 变异，
并靠内部状态快照把「死状态」也纳入断言）。两者合起来证明：
**P4 的勘定标准（`torch.` 节点数 + 行数）是可用的，五步链路是可复用的。**
下一步建议从 `quantization/pack.py` 开始——它和已完成的 `gguf_table.ae` 同属位运算
家族，风险最低、收益（补上量化打包这一环）最高。