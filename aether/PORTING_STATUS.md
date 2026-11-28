# Aether 移植现状（DeepInfer-ECS）

本文说明 `deepinfer-sm86` 的 PyTorch 部分用 Aether（五行）语言重写的实际进度、
验证方式，以及「性能一模一样」这一目标在当前语言/运行时能力下的可达边界。

Aether CLI：Linux `~/aether/bin/aether`（0.3.0，P9 起）；Windows `E:\Aether\bin\aether.exe`（0.2.0，P1–P8 的原始记录）
运行方式：

```bash
# Linux（P9 起；本机实测基线见「第十轮（P9）」）
cd ~/DeepInfer-ECS/aether && ./run_tests.sh             # 全部 26 个脚本，无需任何环境变量（当前基线见「第十四轮（P13）」）
cd ~/DeepInfer-ECS/aether/ecs && aether run test_controller.ae

# Windows（P1–P8 的原始写法）
export AETHER_LIB=E:/Aether/assets/lib
/e/Aether/bin/aether.exe run aether/ecs/test_controller.ae
```

---

## 一、已完成并通过验证

| 子系统 | Aether 实现 | Python 基准 | 断言 |
|---|---|---|---|
| ECS 控制器（热度 / 分层 / LRU / chunk 打包 / profile / Prometheus） | `aether/ecs/controller.ae` | `deepinfer/ecs/controller.py`、`core.py` | **19 / 19** |
| ECS 控制器**轨迹级**对拍（47 步长序列逐步状态逐行比对） | 同上 | 同上（`oracle_controller.py` 直 exec 源码） | **102 / 102** |
| ECS 策略核（C++ → Aether 单二进制，8 个函数浮点位模式对齐） | `aether/ecs/ecs_core.ae` | `deepinfer/ecs/ecs_core.cpp`（`oracle_ecs_core.py` 逐行转写） | **97 / 97** |
| ECS 路由 + all-to-all 传输（专家放置、热复制、失败降级、负载打分、二进制协议） | `aether/ecs/transport.ae` | `deepinfer/ecs/transport.py` | **87 / 87** |
| 多设备运行时工作池（队列深度调度、Future、工厂串行化、优雅关闭） | `aether/ecs/worker_pool.ae` | `deepinfer/ecs/worker_pool.py` | **53 / 53** |
| **三级草稿门控策略核**（α 在线估计 / k 自适应 + 8% 迟滞 / 域分类 / 冷却状态机 / n-gram 索引）★P5 | `aether/specdecode/draft_policy.ae` | `《300tps-融合方案》§4.5`（无 Python 原版，`oracle_draft_policy.py` 即规格） | **169 / 169** |
| **控制面接线**（把上面那颗核搬成 Python 生产模块，挂进 `apps/paged_scheduler.py` 的 decode 循环）★P6 | —（**本轮不加 Aether 断言**：产物是 `deepinfer/engine/` 两个模块 + 继承式调度器 + pytest） | `《300tps-融合方案》§4.5.6` 三个接入点 | —（pytest **58**） |
| **采样面：精确拒绝采样**（让 `temperature > 0` 也能无损走推测路径，补上 P5/P6「采样一律 k=0」的缺口）★P7 | —（**同样不加 Aether 断言**：产物是 `deepinfer/engine/spec_sample.py` + 调度器采样分支 + pytest） | `《300tps-融合方案》§4.5.4` | —（pytest **25**） |
| **双分布拒绝采样**（草稿从分布 q 采样时的通用式，形态 C 的算法前置；含变异检验）★P8 | —（**不加 Aether 断言**：纯 Python 控制面，CPU 可验） | `《300tps-融合方案》§4.5.4` / Leviathan et al. 2023 | —（pytest **8** + 变异 5/5） |

合计 **358 条断言，全部通过**（`19+102+97+87+53`），连跑结果稳定。

> 前两行是同一个 `controller.ae` 的两层验收：`test_controller.ae` 证明「结论对」
> （19 条断言级），`test_controller_trace.ae` 证明「过程也对」（把同一条 47 步序列
> 在两侧各重放一遍，每步可观测状态压成一行规范文本逐行比对，`use_cpp=True/False`
> 两条轨迹都在内）。`ecs_core` 那条同理：本机无 g++/clang++，改用 `ecs_core.cpp`
> 的逐行 Python 转写做基准，浮点走 `struct.pack("<d")` 的 16 位十六进制位模式比对，
> 绕开 `str(10.0)` 可能输出 `'10'` 的呈现差异。

> 踩坑记录：Aether 会自动调用模块顶层的 `main()`。测试脚本若同时定义了
> `def main()` 又显式调用 `main()`，整套用例会执行两遍、计数器翻倍（表现为
> 「38/38」实为 19 条跑两遍）。入口函数改名为 `run_all()` 即可。

五个测试脚本：

- `aether/ecs/test_controller.ae`
- `aether/ecs/test_controller_trace.ae`
- `aether/ecs/test_ecs_core.ae`
- `aether/ecs/test_transport.ae`
- `aether/ecs/test_worker_pool.ae`

### 第二轮（P1）：策略层十个模块

| 模块 | Aether 实现 | Python 基准 | 断言 |
|---|---|---|---|
| 指标聚合（p50/p95/p99、吞吐、命中率） | `aether/engine/metrics.ae` | `deepinfer/engine/metrics.py` | **14 / 14** |
| MoE 专家布局（dense/moe 拆分、层判定、专家计数） | `aether/moe/layout.ae` | `deepinfer/moe/layout.py` | **32 / 32** |
| 量化格式定义与尺寸计算 | `aether/quantization/formats.ae` | `deepinfer/quantization/formats.py` | **64 / 64** |
| Python 兼容的 repr/JSON 视图 | `aether/quantization/pyrepr.ae` | `deepinfer/quantization/pyrepr.py` | **33 / 33** |
| 属性字典（嵌套包裹、`+`/`\|` 合并、repr） | `aether/core/attrdict.ae` | `deepinfer/attrdict.py` | **43 / 43** |
| 专家传输后端（零拷贝 / 拷贝式、指标、能力探测） | `aether/moe/memory_backend.ae` | `deepinfer/moe/memory_backend.py` | **188 / 188** |
| 环境变量注册表（59 条目 × 17 输入、缓存、rearm、跨条目依赖） | `aether/environ.ae` | `deepinfer/environ.py` | **1204 / 1204** |
| OLMoE 结构描述（GGUF 元数据校验、MoE 层识别、GQA 分组） | `aether/moe/olmoe_spec.ae` | `deepinfer/moe/olmoe_spec.py` | **455 / 455** |
| GGUF 分片发现（命名规则、序号连续性、跨分片张量定位） | `aether/moe/gguf_split.ae` | `deepinfer/moe/gguf_split.py` | **156 / 156** |
| 专家 worker 池（least_in_flight / round_robin、pending 打标、聚合指标、幂等关闭） | `aether/moe/expert_worker_pool.ae` | `deepinfer/moe/expert_worker_pool.py` | **877 / 877** |

**上表十个模块合计 3066 条断言，全部通过**（`14+32+64+33+43+188+1204+455+156+877`）。

### 第三轮（P2）：模型描述层两个模块

| 模块 | Aether 实现 | Python 基准 | 断言 |
|---|---|---|---|
| 模型族抽象（5 族适配器、33 字段 `ModelSpec`、dtype 映射、校验、`to_gpt_config` / `to_model_config`） | `aether/model_spec.ae` | `deepinfer/model_spec.py` | **7126 / 7126** |
| Qwen2 config 兼容封装（`model_type` 前缀校验 + 委托） | `aether/hugging_face/qwen2_config.ae` | `deepinfer/hugging_face/qwen2_config.py` | **204 / 204** |

**P2 合计 7330 条断言，全部通过。**

`model_spec` 的 7126 条按 12 个段铺开，每段对应一个被测入口：

| 段 | 条数 | 覆盖内容 |
| --- | --- | --- |
| `dtype` | 19 | `_dtype()` 的 6 个别名 + 3 个 dtype 对象 + 非字符串入参的报错 |
| `dtype_via_parse` | 19 | 同一批输入从 `parse` 入口走一遍（`dtype` 字段的回落路径） |
| `single_eos` | 19 | `_single_eos()`：`None` / 单值 / 单元素列表 / 多元素列表 / 非整型 |
| `eos_via_parse` | 19 | 同上，经 `parse`（`eos_token_id` 缺省时的推断） |
| `parse` | 78 | 56 条 ok（逐字段 + 逐键序）+ 22 条错误（kind + message 逐字） |
| `adapters` | 15 | 12 条 `get_adapter` 命中/未命中 + 3 条族名清单 |
| `families` | 1 | `supported_families()` 的顺序 |
| `validate` | 21 | 9 条错误文案 + 错误优先级 + 6 条合法路径的副作用 |
| `direct` | 15 | 直接构造 `ModelSpec`：`num_key_value_groups`、`to_gpt_config`、`to_model_config`、`to_dict` 33 字段 |
| `build` | 1 | `build_model_config` 整棵树（keys / values / mask / gpt_keys / gpt_values） |
| `load` | 1 | `load_model_spec` 从 `model_spec_fixture.json` 读盘 |
| `reprs` | 12 | `_py_repr_tuple` / `_py_repr_container` 的 12 条直接断言（基准取 Python 内建 `repr()`） |

> 7126 这个数字不是「跑了 7126 个不同输入」——它是**断言条数**：56 条 ok 用例每条
> 比 ~120 个字段/键位，15 条 direct 用例每条比 ~125 个位置，加上 4×19 的 dtype/eos
> 矩阵和 12 条 repr 直接断言。所以它同时具备「输入域宽」和「观察面细」两个维度。

`qwen2_config` 的 204 条只有两个观察点（异常 kind + message），但 12 条错误用例把
`!r` 的每一条边界都单列了：普通串、空串、大小写不同、`qwen2.5`、整数、布尔、浮点、
`None`、缺键、含单引号的串、同时含单双引号的串。每条的期望文案都来自原版那一行
f-string，不是照抄。

把仓库里**全部 22 个测试脚本**一起跑（P0 五个 + P1 十个 + P2 两个 + P3 两个 + P4 两个 + P5 一个），
断言合计 **13671 条，fail=0**。分解：`358 + 3066 + 7330 = 10754` 是 P0–P2 的
原有 17 脚本基线（三个章节的合计正好对上），P3 新增两个脚本各算各的：
`test_gguf_index.ae` 1708 条 + `test_gguf_table.ae` 959 条；P4 新增两个脚本：
`test_engine_type.ae` 34 条 + `test_span_index.ae` 47 条；P5 新增一个脚本：
`test_draft_policy.ae` 169 条。即
`10754 + 1708 + 959 + 34 + 47 + 169 = 13671`。一条命令复现：

```bash
cd X:/DeepInfer-ECS/aether
./run_tests.sh              # 全部 22 个脚本
./run_tests.sh moe ecs      # 按路径关键字过滤
```

> **为什么 959 而不是 704。** `HANDOFF_P3.md` §4.4 预估三份基准合计约 704 条
> （34 + 7 + 1 + 558 + 104）。实际建成 959 条，差额来自「一条基准行拆成多条断言」：
> `S` 行拆 4 项（name / block_size / type_size / dequantizable）→ 34×4 = 136
> （预估 34）；`G` 行拆 3 项（count / cols / hex）→ 7×3 = 21（预估 7）；
> `K` 行拆 2 项（count / hex）→ 2（预估 1）；`DQ` 行拆 2 项（count / hex）→
> 104×2 = 208（预估 104）；`float` 段 558 条本来就一条一断言 → 558（一致）；
> 另加 `grid_delta` 34 条（§4.4 未列出，见下）。合计 136+21+2+558+208+34 = 959。
>
> **`grid_delta` 这 34 条是补漏来的。** `test_gguf_index.ae` 的 `sizes` 段有意
> 不覆盖 `grid_shape` / `grid_delta`（见该文件头注），把这两列留给本脚本；但
> §4.1 的 `G` 行只有「有网格的 7 个 qtype」的摊平数值，没有 delta 列。而实现侧
> `grid_delta()` 对无增量格式返回 **0.0**、基准 JSON 里对应位置是 **null**，两侧
> 编码不同、本身就需要一条显式断言来桥接。故 `test_grid_delta` 直接读
> `expected_gguf_index.json` 的 `sizes.table.<qtype>.grid_delta`，34 个 qtype 全覆盖。
> 该段做过变异验证：把 `GRID_DELTA_VALUE`（0.125）改成 0.25，精确失败 10 条 ——
> `grid_delta[19]` / `grid_delta[29]`（这两个 qtype 是有 delta 的），加上
> `DQ[IQ1_S/*]` / `DQ[IQ1_M/*]` 各 4 个 seed 共 8 条 `.hex`（这两个格式的反量化
> 确实吃 delta）。其余 32 条 `grid_delta` 断言不动，说明断言没有互相污染。
> `pass=949 fail=10`，还原后回到 `pass=959 fail=0`。

### 第四轮（P4）：引擎枚举 + 文本跨度索引

P3 收尾时 `PORTING_STATUS.md` 表格内的既定待移植项已全部 ✅。P4 是**自行勘定**的
新增范围：按「AST `torch.` 节点数 + 行数」筛出可行性最高的两个零张量/纯算法模块，
用同一套「基准先行 → 移植 → 回归 → 变异验证」方法落地。

| 模块 | Aether 实现 | Python 基准 | 断言 |
|---|---|---|---|
| 引擎类型枚举（3 成员 `enum.Enum` + `default_zero_overhead_scheduling` 属性） | `aether/engine/engine_type.ae` | `deepinfer/engine/engine_type.py` | **34 / 34** |
| 文本跨度索引 + 上下文装配（倒排检索、长度归一打分、同分按 span_id 升序、sink/retrieved/recent 拼接） | `aether/moe/span_index.ae` | `deepinfer/moe/span_index.py` | **47 / 47** |

**P4 合计 81 条断言，全部通过**（`34 + 47`）。两个模块都是 `torch.` 节点 = 0 的纯逻辑
（`span_index` 仅顶部有一句 `import torch` 供类型注解，oracle 注入桩即可整份 exec 原版）。

验收细节：

* `engine_type` 34 条：把 Python `enum.Enum` 的可观测面逐条复刻——`name`/`value`、
  `str`/`repr`、`@property`、迭代顺序、按值查表、按名查表、非法值
  `ValueError: 5 is not a valid EngineType`（文案逐字）、缺失键 `KeyError: 'X'`（含引号）、
  **`Enum ≠ 其 value`**（两个方向都为 False）、`by_value` 返回模块级 `const` 的同一性。
  变异测试 5/5 命中（`engine/mutation_check_engine_type.py`）。
* `span_index` 47 条：`add_document`（整除/余数/超大/空/`span_size=1`/`span_size<=0` 抛错
  文案）、`search`（基本排序、**同分按 span_id 升序**、长度归一两个方向、`top_k` 截断 /
  `top_k<=0` / 空 query / 无命中、0 分过滤）、`assemble_context`（positions=range、
  provenance 三态 `sink:-1` / `retrieved:i` / `recent:-1`）、`assemble_from_index`
  （返回 `(context, ranked)`），外加**内部状态快照**（`_lengths` / `_postings` 逐项）。
  变异测试 8/8 命中（`moe/mutation_check_span_index.py`）。

> **两条「等价变异」的判定（避免误报判别力不足）**：
> 1. `span_index._lengths` 在 Python 原版里**只写不读**（`grep` 证实无任何读取点），
>    所以「把 `_lengths[span_id]` 记成 1」对行为无影响——这不是断言失灵，是源码本身
>    的死状态。为既忠实复刻又让漂移可捕获，本移植**保留**该校验并通过
>    `length_for_test` / `postings_for_test` 两个接缝把内部状态也逐项断言。
> 2. `search` 里的 `if score > 0.0` 过滤同样是**死代码**：候选集只来自命中 query token
>    的 span，故 `hits ≥ 1`、`score` 恒 > 0，Python 侧也从不触发该分支。移植保留同语义，
>    不纳入变异测试（改它等价于改注释）。

P4 产物（6 个实现/测试 + 4 个基准）：

```
engine/engine_type.ae              90 行   引擎类型枚举
engine/test_engine_type.ae        177 行   34 条断言
engine/mutation_check_engine_type.py       5 条语义变异
oracle_engine_type.py                      exec 原版导出基准（纯标准库，零桩）
expected_engine_type.json                  16 个基准键
moe/span_index.ae                 199 行   文本跨度索引 + 上下文装配
moe/test_span_index.ae            319 行   47 条断言
moe/mutation_check_span_index.py           8 条语义变异
oracle_span_index.py                       注入 torch 桩 + 注册 sys.modules 后 exec 原版
moe/expected_span_index.json               24 个基准键（含内部状态快照）
```

复现（三条命令，输出即本文数字）：

```bash
cd X:/DeepInfer-ECS/aether
python oracle_engine_type.py && python oracle_span_index.py   # 重生成基准（幂等）
python engine/mutation_check_engine_type.py                   # 5/5 DETECTED
python moe/mutation_check_span_index.py                       # 8/8 DETECTED
./run_tests.sh                                                # 21 脚本 / pass=13502 fail=0
```

`run_tests.sh` 从脚本自身目录启动每个测试，只认统一的汇总行 `---- pass=N fail=M`，
没有汇总行即判失败。此前手工循环误报了 4 个「失败」，原因有两个：两个脚本按 cwd
读基准 JSON（见下方坑位「`sys.argv[0]`」），另两个的汇总行是 `通过 87，失败 0`
这种别的格式、匹配不上。现已全部统一。

### 第五轮（P5）：三级草稿门控策略核（`draft_policy`）

P4 收尾后转而实施《单用户 300 TPS 融合方案》`300tps-融合方案.md`。方案 §9 划界明确：

> **Aether 写**：α 在线估计、k 自适应、域分类、n-gram 索引、冷却状态机 —— 全是控制面。
> **别用 Aether 写**：反量化 kernel、MLA 算子、all-to-all 打包 —— 数据面留 CUDA。

所以本轮在 Aether 轨道内只落地方案 §4.5 的**控制面** `draft_policy`。这一模块在
`deepinfer/` 下**确实不存在**（全仓 grep 无 `spec_decode` / `draft_model` / `accept_len`
的实质命中），因此 oracle 的角色从「转写原版」升级为「把方案钉成可执行规格」。

| 模块 | Aether 实现 | 规格来源 | 断言 |
|---|---|---|---|
| 三级草稿门控策略核（`p_step_ms`/`τ`/`tps`/`best_k`/`select_tier`/`batch_k` + `DraftPolicy` 冷却状态机 + `NgramIndex` 最长后缀续写） | `aether/specdecode/draft_policy.ae` | `oracle_draft_policy.py`（方案 §4.5 的可执行规格） | **169 / 169** |

**P5 新增 169 条断言，全部通过**；P3/P4 的 21 个脚本数字**一分未动**，全量
`13502 + 169 = 13671`。

169 条按 `test_*` 函数分解（实测）：

| 函数 | 条数 | 覆盖 |
|---|---|---|
| `test_constants` | 9 | 9 个模块级常量逐字 |
| `test_enums` | 15 | 3 域名 + 7 条枚举语义（`==`/`!=`/`int()`）+ 4 档名 + 3 个域上限 |
| `test_p_step` | 7 | `p_step_ms(k)` 的 k=0..6（浮点逐字符） |
| `test_tau_tps` | 42 | 3α × 7k × {τ, tps} 两两比对 |
| `test_doc_table` | 3 | **§4.5.2 表 18 格整数复现**（3α 各一行） |
| `test_kstar` | 17 | 5α × {math, general, code} 共 15 + `cap<1` 两条边界 |
| `test_select_tier` | 18 | 3 域 × 3α × {cap_hit 真/假} |
| `test_batch_k` | 4 | 空 / 单元素 / 混合取 min / 全零 |
| `test_policy_trace` | 47 | 10 步 × 4 字段（α/k/cd/tick）= 40 + tick40/tick41 各 3 + `t_base` 1 |
| `test_ngram` | 7 | 二元转移 / 单步 / 无命中 / 频次优先 / 同频取小 id / **最长后缀优先** / k 截断 |
| **合计** | **169** | `9+15+7+42+3+17+18+4+47+7 = 169` |

#### 本轮最有价值的结论：§4.5.2 的闭式反解与 18 格自证

方案正文只给了「逐位衰减模型 τ=1+Σαⁱ」与参数 `T_base=4.5`、`growth=0.06`，**没写每步耗时
`T_step` 的公式**，只在 §4.5.2 给了一张 3 列 × 6 行的整数 TPS 表。若照抄不反解，移植就没有
判别力（只能"抄数"）。反解得：

```
T_step(k) = T_base·(1 + growth·k) + c·k = 4.5·(1 + 0.06k) + 0.07k
```

其中 `c = 0.07 ms` 正是 §4.5.1 表里「1B-Q4 / 0.5 GB → **0.07 ms**」那一格——**两个常数在
文档内部自洽，不是凑出来的**。用它重建 §4.5.2 三列共 **18 格**，与原文**逐格相同**：

| α \ k | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 0.50 | 310 | 338 | 340 | 331 | 318 | 303 |
| 0.70 | 351 | 423 | 459 | 473 | 474 | 468 |
| 0.85 | 382 | 497 | 577 | 633 | 670 | 693 |

该表被写进 oracle 的 `_doc_table_selfcheck()` 作**硬断言**：理解错了公式，连基准都生不出来，
而不是"生出一份错的基准"。反证记录：仅用 `T_base(1+gk)`（漏掉 `c·k`）时 α=0.7 得
`[356,435,477,497,503,500]`，与原表不符；补上 `c·k` 后逐格相同。

#### 其余实现要点（逐条对应 §4.5）

* **α 在线估计**（§4.5.5-1）：每 `(tier,domain,position)` 独立维护 `EWMA(accepted)` /
  `EWMA(drafted)`（窗口 0.8），`α=(acc+1)/(tri+2)` 做 Laplace 平滑（空状态自然给 0.5）。
  **明确禁止池化 accepted/drafted**（方案原话），这被做成一条变异测试。
* **k 自适应 + 8% 迟滞**（§4.5.5-2）：`best_k=argmax τ(k)/T_step(k)`（同分取小 k）；
  切换需新 k 的 TPS 超过当前 k 的 8%，否则维持——`policy_trace` 中 tick0–6 的 `k=4` 正是
  迟滞压住的结果。
* **域上限**（§4.5.5-3）：数学 3 / 对话 6 / 代码 8（§4.5.5 原文「数学 2~3」取上限 3）。
* **冷却状态机**（§4.5.5-3）：逐位接受率连续 3 步 < 0.35 即冷却 32 步。`policy_trace` 锁死
  了 tick9 触发（`cooldown_until=9+32=41`）、tick40 仍在冷却（k=0）、tick41 解除（k 恢复 2）。
* **n-gram 索引**（§4.5.4 第一档，成本≈0）：只做确定性「最长后缀命中 → 频次最高 → 同频取
  小 id」的贪心续写，不做概率建模。

P5 产物（3 个实现/测试 + 1 个基准 + 1 个 oracle）：

```
specdecode/draft_policy.ae             359 行  14192 B  三级草稿门控策略核（enum + 纯函数 + DraftPolicy + NgramIndex）
specdecode/test_draft_policy.ae        311 行  12377 B  169 条断言
specdecode/mutation_check_draft_policy.py  203 行  8267 B  11 条语义变异（11/11 命中）
oracle_draft_policy.py                 517 行  21416 B  方案 §4.5 的可执行规格（内建 §4.5.2 表自证）
specdecode/expected_draft_policy.json             12 个顶层基准键
```

复现（三条命令，输出即本文数字）：

```bash
cd X:/DeepInfer-ECS/aether
python oracle_draft_policy.py                     # 重生成基准（幂等，内建自证）
python specdecode/mutation_check_draft_policy.py  # 命中 11 / 有效变异 11
./run_tests.sh                                    # 22 脚本 / pass=13671 fail=0
```

> **⚠ 编号消歧**：方案 §7 自带一套 `P0–P3`（CUDA Graph → 融合反量化 → 三级草稿 → EP 拓扑），
> 与本仓库的 `P0–P5`（按模块批次编号）**同名不同义**。本文的 `P5` 指「第六批移植」，对应
> 方案的 §4.5（三级草稿控制面），与方案 §7 的 `P2 三级草稿` 只是内容相关、编号无关。

> 其中 `memory_backend` 的 188 条不是逐函数抽查，而是 **11 步 + 5×4 步的完整
> 操作轨迹**：每一步都记录返回值、`chunks` / `bytes_staged` / `peak_inflight` /
> `in_flight` / `closed` 与 `metrics()` 的 JSON 快照，连「关闭后再 submit 报
> `RuntimeError: expert transport is closed`」「`in_flight` 被 `max(0, n-1)`
> 夹到 0」「submit 后改 tokens 内容、`wait` 能读到改后的值（证明零拷贝）」都
> 在断言里。

> `environ` 的 1204 条是 **59 个条目 × 17 种原始输入的完整笛卡尔积**，不是抽查：
> `parsers` 1003 条（59×17，逐条比对解析结果的类型与值）+ `parsers_dep` 51 条
> （3 个依赖型条目 ×17）+ `defaults` 59 + `resolve_set` 59 + `cache` / `cross_dep` /
> `errors` 32。`defaults` 那 59 条本身就是「空环境下 59 个默认值全对」，等于把
> 注册表里每一条默认值都钉死了。
>
> 这套断言做过**变异测试**验证非空跑：把 `NCCL_NUM_SMS` 默认值 32 改 33、给
> `ENGRAM_FORCE_GPU_STORAGE` 加 `or true` 破坏短路，结果 `pass=1194 fail=10`，
> 失败项精确落在 `parsers[NCCL_NUM_SMS][0]`、`parsers[ENGRAM_FORCE_GPU_STORAGE]`
> 的 6 个假值输入、`defaults` / `resolve_set` 的同名条目、以及
> `cross_dep.engram_falsy_with_nvidia`——一处没错、一处没漏。

> `expert_worker_pool` 的 877 条同样做过变异测试，而且这次把判据收紧到
> **「失败 case 集合与预期完全相等」**（多一个说明断言波及别处，少一个说明
> 该语义没被覆盖）。注入 14 个可编译的局部变异，14 个全部精确命中：
>
> | 变异 | 结果 | 失败 case 数 |
> | --- | --- | --- |
> | `least_in_flight` 的 `value < lowest` 改 `>`（选最忙） | `pass=830 fail=47` | 4 |
> | `round_robin` 的 `index = self._next % n` 改成恒 `0` | `pass=870 fail=7` | 1 |
> | tie-break 的 `candidates[self._next % ...]` 改成 `candidates[0]` | `pass=820 fail=57` | 4 |
> | `imbalance` 下界判据 `value < lo` 改 `>` | `pass=873 fail=4` | 4 |
> | 关闭检查加 `and false`（关闭后仍可提交） | `pass=871 fail=6` | 1 |
> | `totals` 的 `total += int(iv)` 改 `+= 0` | `pass=848 fail=29` | 10 |
> | 外壳 pending 的 `if hi != null` 加 `and false` | `pass=876 fail=1` | 1 |
> | `close()` 去掉幂等短路 | `pass=875 fail=2` | 1 |
> | str 型 `in_flight` 多算 1 | `pass=876 fail=1` | 1 |
> | float 型 `in_flight` 多算 1 | `pass=876 fail=1` | 1 |
> | slots pending 不再包 `PooledPending` | `pass=870 fail=7` | 1 |
> | `_assigned[index] += 1` 改 `+= 0` | `pass=824 fail=53` | 17 |
> | 允许空 client 列表（`length == 0` 改 `< 0`） | `pass=875 fail=2` | 1 |
> | 不校验 `strategy` 取值（第二个条件改 `and false`） | `pass=875 fail=2` | 1 |
>
> 有两条值得单独说明，因为它们证明断言不是「一律全崩」而是**按语义分域**：
> 把 `least_in_flight` 改成选最忙时，`least_in_flight_tie_rotates` **不失败**
> ——它的 worker 初始 `in_flight` 全相同，`<` 和 `>` 求出的 `lowest` 都是该值，
> 候选集一样，行为确实没变；把 tie-break 游标写死时 `least_in_flight_busy`
> 同样**不失败**——它的 `in_flight` 互不相同，候选集恒为 1 个，tie-break 用不上。
> 两处「没亮」都是语义上应该没亮。
>
> 变异脚本 `aether/moe/_mutate_pool.py` 只作临时验证用，跑完即删（含备份
> `_ewp_backup.ae`）。第一轮有两条变异改法直接触发编译期报错（`hi.inner` 在
> `hi` 被判空后不可访问 / `except Exception:` 没绑定变量），那只说明编译器挡住了，
> 不构成有效变异，已改成能编译的写法重测。

`model_spec` 的 7126 条同样过了变异测试，判据与 `expert_worker_pool` 一致：
**「失败标签集合与预先声明集合完全相等」**——多一个说明变异波及了不该影响的语义，
少一个说明该语义没被覆盖。注入 **12 个能编译的局部变异，12 个全部精确命中**：

| 变异 | 结果 | 失败段 |
| --- | --- | --- |
| `_py_repr_tuple` 单元素分支去掉尾随逗号（`("a",)` → `("a")`） | `pass=7120 fail=6` | `parse`, `reprs` |
| `_architectures_equal` 忽略长度差异（只比前项） | `pass=7124 fail=2` | `parse` |
| `_dtype` 的 `fp16` 落到 `float32` | `pass=7120 fail=6` | `dtype`, `dtype_via_parse`, `parse` |
| `_dtype` 的空值回落改成 `float32` | `pass=7112 fail=14` | `dtype`, `dtype_via_parse`, `parse` |
| `_single_eos` 多元素列表取首位而非末位 | `pass=7112 fail=14` | `single_eos`, `eos_via_parse`, `parse`, `build`, `load` |
| `num_key_value_groups` 用 `num_attention_heads` 而非 KV 头数 | `pass=6913 fail=213` | `direct`, `parse`, `build`, `load` |
| `validate` 允许 `sliding_window = 0`（`>= 1` 改 `>= 0`） | `pass=7124 fail=2` | `validate` |
| `_truthy` 把空 list 判为真 | `pass=7122 fail=4` | `dtype`, `dtype_via_parse` |
| `to_gpt_config` 的 `raw != 0` 删掉（保留原始 0） | `pass=7124 fail=2` | `direct` |
| `to_gpt_config` 的 `act_type` 去掉 `torch.` 前缀 | `pass=6982 fail=144` | `direct`, `parse`, `build` |
| `_py_repr_tuple` 多元素分支用方括号 | `pass=7123 fail=3` | `reprs` |
| `_py_repr_container` 布尔值小写（`True` → `true`） | `pass=7125 fail=1` | `reprs` |

> 这一轮有两个发现，都不是「跑绿了」而是「跑绿了但在骗人」：
>
> **一、`to_gpt_config` 的真值语义存在真实覆盖漏洞。** 首轮注入
> `raw != 0` → `raw != null` 时出现 `pass=7120 fail=0` 的**零失败**。读代码后确认
> 这是真漏洞不是变异无效：`model_spec.py` 里 `(self.sliding_window or -1, -1)` 是
> **Python 真值判断**，`0 or -1 → -1`，但 `parse` 路径上 `validate()` 会先抛
> 「sliding_window >= 1」，`build` 的 fixture 根本没有 `sliding_window` 键，所以
> 全仓没有一条用例能走到「`use_sliding_window=true` + `sliding_window=0`」这个组合。
> 修法是在 `DIRECT_CASES` 补 3 条：（`swa_on` 正常开窗 / `swa_on_window_zero`
> 开窗但窗口 0 / `swa_window_zero_off` 窗口 0 但不开窗），后两条必须走 `direct`
> 才到得了 `to_gpt_config`。补完后该变异精确命中 `direct`，`fail=2`。
>
> **二、两个测试接缝零调用。** `test_model_spec.ae` 里 `repr_tuple_for_test` /
> `repr_container_for_test` 一次都没被调用（`grep -c` 返回 0），只被开发期的
> `_probe_p28.ae` 探针用过——也就是说 `_py_repr_tuple` 的多元素分支和空元组分支
> 在 7020 条里**从未被断言**。补了 `test_reprs` 段 12 条，基准直接取 Python 内建
> `repr()`（Python 侧没有同名函数可调，内建 repr 才是被复刻的权威语义）：
> `("a",)` / 两元素 / 三元素 / 含单引号 / 空元组 + `["a","b"]` / `["it's"]` /
> `[1,2]` / `[1.5,-0.25]` / `[True,False]` / `{"type":...}` / `[]`。断言数
> `7020 → 7114 →（+12 reprs）→ 7126`。
>
> 另有 **5 条首轮 MISS 是我的声明写错了，不是断言错**，全部可由代码解释，已修正
> 声明并写进脚本注释：
>
> - `tuple_repr_drops_trailing_comma` 多算了 `validate`——`_py_repr_tuple` 只有两个
>   调用点（`:720` / `:730`），都在 `parse` 的报错文案里；`validate` 走的是
>   `_py_repr_str` / `_py_repr`，压根不经过元组。
> - `dtype_fp16_maps_to_float32` 少算了 `parse`——`qwen2_dtype_fp16` 那条 ok 用例
>   断言了 `fields.dtype == "torch.float16"`，改映射必然连带它。
> - `dtype_default_float32` 多算了 `single_eos` / `eos_via_parse` / `direct`——
>   `direct` 的 dtype 走构造器里的 `_dtype_of("float16")`（`:494`）或由 overrides
>   给定，**根本不调用 `_dtype(value)`**，改它不影响 direct。
> - `single_eos_takes_last` 少算了 `build` / `load`——两个 fixture 的
>   `eos_token_id` 都是 `[1, 2]`，取末位会从 1 变 2。
> - `truthy_empty_list_is_true` 多算了 `parse` / `direct`——`qwen2_arch_empty_list`
>   后面有 `if len(architectures) > 0` 兜着，`qwen2_tokens_empty_list` 走
>   `_single_eos` 的 `len(items) == 0` 分支不经 `_truthy`，`direct` 无空 list 输入。
>
> 12 个变异每次都由脚本 `finally` 块还原源码，`model_spec.ae` 的 md5 全程
> `162186d8e19f356ee9fa175f7a19dbc6` 未变；还原后 `pass=7126 fail=0`。
> 变异脚本 `aether/_mutate_model_spec.py` 同样只作临时验证用，跑完即删。

`gguf_index` 的 1708 条走的还是同一套判据，但这一轮把它做成了**可复跑的常驻工具**
而不是一次性脚本 —— `aether/moe/mutation_check.py`（430 行）。理由：`HANDOFF_P3.md`
§8 把「失败标签集合与预先声明集合完全相等」列成了**硬性判据**，一个一次性的临时
脚本没法在后续改动里继续当护栏。5 个变异全部精确命中：

| ID | 变异 | 结果 | 失败标签数 |
| --- | --- | --- | --- |
| M1 | `byte_shape` 末维少乘 `block_size`（`// block_size * type_size` → `// type_size`） | `pass=1610 fail=98` | 98 |
| M2 | 删掉 `alignment` 的 2 的幂次校验（只留 `< 1`） | `pass=1705 fail=3` | 3 |
| M3 | `rank` 上界从 8 放宽到 16 | `pass=1707 fail=1` | 1 |
| M4 | 报错文案 `invalid GGUF alignment` → `refused GGUF alignment` | `pass=1704 fail=4` | 4 |
| M5 | `data_start` 用 floor 对齐而非 ceil | `pass=1354 fail=354` | 354 |

> 这一轮有两条方法论上的收获，都是「差点写错结论」：
>
> **一、声明集合必须从基准 + 夹具字节独立推导，不能从实测反推。** 若先跑变异拿到
> 354 条失败标签、再把它写成「声明」，判据就退化成同义反复。所以脚本里内置了一个
> **不依赖被测实现**的独立 GGUF 头部解析器（`_parse_header`），逐字节走完
> magic/version/counts/metadata/tensor 描述，再用它算每个张量的真实 `data_start`
> 与 floor 后的 `data_start`，逐段比对两处读出的字节区间是否相同 —— 相同则不声明。
>
> **二、M5 首轮「多失败 344 条」不是隐藏耦合，是我的声明推导不全。** 最初 `declare_m5`
> 只声明了 10 条（`tensors[].data_start` 那一条），实测 354 条，按字面判据应当
> 判「测试有隐藏耦合」并去删断言 —— 那是**错的**。修正后预测 354 = 实测 354，逐项
> 对得上：11 `raw_whole_u8` + 11 `raw_head_u8` + 10 `raw_tail_u8` + 8
> `tensors[].data_start` + 1 `inspect.data_start` + 104 `raw_u8` + 100 `read_tensor`
> （104 减 4 条 BF16）+ 104 `dequantize_direct` + 2 `ok_mmap/ok_nommap` + 3
> `truncated_1/16/64` = 354。教训写进了函数 docstring：**影响面必须按夹具字节算，
> 只看 `.data_start` 一条断言是漏的**。
>
> 三处「看起来该失败但其实不该」的例外也都在声明里显式处理了：BF16 的
> `read_tensor` 基准本身就是 `NotImplementedError`（走非量化分支直接拒，不碰字节）；
> `ok_mmap` / `ok_nommap` 拼的是 `version|data_start|names`，所以必失败；
> `truncated_4096` 是头部本身读不全、够不到 `data_start`，所以不动。
>
> 注入机制的安全边界：每个变异用**唯一锚点字符串替换**（`original.count(old) != 1`
> 直接抛错，保证定位不歧义），`finally` 无条件回滚，回滚后比对文件字节级一致，
> 最后再复跑一次确认 `pass=1708 fail=0`。任一环节不满足就以非零码退出。

十个测试脚本（P1/P2 部分）：

- `aether/engine/test_metrics.ae`
- `aether/moe/test_layout.ae`
- `aether/quantization/test_formats.ae`
- `aether/quantization/test_pyrepr.ae`
- `aether/core/test_attrdict.ae`
- `aether/moe/test_memory_backend.ae`
- `aether/test_environ.ae`
- `aether/moe/test_olmoe_spec.ae`
- `aether/moe/test_gguf_split.ae`
- `aether/moe/test_expert_worker_pool.ae`

P3 新增两个（结构层与数值层各一）：

- `aether/moe/test_gguf_index.ae` —— 1708 条，四段（sizes / tensors / dequant / errors）
- `aether/moe/test_gguf_table.ae` —— 959 条，五段（S / G / K / float / DQ）+ `grid_delta`

### 第七轮（P6）：控制面接线（方案 §4.5.6 三个接入点）

**这一轮与前六轮性质不同：不加任何 Aether 断言。** P5 的 `draft_policy.ae` 是一颗纯逻辑核，
一次都没在真实调度器里跑过；P6 把它搬成 Python 生产模块并接进 `apps/paged_scheduler.py`
的 decode 循环，判据从「`pass=N fail=0`」换成**逐位等价**。

| 产物 | 位置 | 规模 | 作用 |
|---|---|---|---|
| 控制面生产正源 | `deepinfer/engine/draft_policy.py` | 380 行 | `oracle_draft_policy.py` 的 `DraftPolicy`/`NgramIndex`/纯函数原样搬入（唯一正源，禁二份实现）+ `bucket_position` |
| 推测解码原语 | `deepinfer/engine/spec_decode.py` | 310 行 | `match_prefix` / `plan_k` / `resolve_tier` / `plan_batch_km1` / `DraftProposer` 协议 + `Null`/`Ngram`/`Scripted` 三实现 + `ProposerSet` / `accepted_and_bonus` |
| 继承式接线 | `apps/spec_paged_scheduler.py` | 582 行 | 覆写 `_submit_request` / `_prepare_decode_work` / `_finish_decode_work`；**基类文件零改动** |
| 离线装包通路 | `tools/fetch_wheels.py` | 151 行 | 绕过 pip finder 的 403，直打 PyPI simple API 抓 wheel |

三个接入点（详细设计见 `aether/HANDOFF_P6.md` §3）：

```
① _submit_request        入队前写 request.domain（域 → 档位上限的输入）
② _prepare_decode_work   算每请求 k → k_max = min(k) → 预留块(k_max) → 出草稿 → 组 [B, k_max+1]
③ _finish_decode_work    采样 len(draft)+1 位 → 链式验证 → cached_tokens += 1+m → record/advance
```

**「数据面零改动」的根据**（本轮最硬的一条推导）：基类维持
`cached_tokens == prompt_length + len(generated_ids) - 1`。一次喂 `k+1` 个 token、接受 `m` 个后
`len(generated_ids) += m+1`，同时 `cached_tokens += m+1`，不变量继续成立。位置 `C+m+1..C+k`
的垃圾 KV 无需清理：下一轮 `make_views` 用新 `seq_lens` 指位，`PagedLayerKVCache.update`
按 `seq_lens` **定位写而非追加**，自然覆写。

复现（输出即本文数字）：

```bash
cd X:/DeepInfer-ECS
PY=C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe
$PY -m pytest tests/engine/test_draft_policy.py tests/engine/test_spec_decode.py -q   # 43 passed
$PY -m pytest tests/apps/test_spec_paged_scheduler.py tests/apps/test_paged_scheduler.py -q  # 26 passed
$PY -m pytest tests/ -q        # 4 failed, 299 passed, 94 skipped, 6 errors（失败项见 HANDOFF_P6 §8）
                               # ↑ P6 当时的值；P7 后为 324 passed（见下一节）
```

**58 条新用例的分布**（12 + 31 + 15）：`test_draft_policy.py` 12 条逐函数对拍 oracle；
`test_spec_decode.py` 31 条覆盖 k 规划/档位降级/提案器/接受前缀；`test_spec_paged_scheduler.py`
15 条覆盖域解析 3 + 零回归 3 + 逐位等价 3 + n-gram 2 + 采样回退 2 + 混合批 1 + 生命周期 1。

两条硬判据：

* **零回归**：`spec_enabled=False`（默认）时三个接入点全部直落基类，基类 **11** 个老用例
  一字未改、全绿，且 `decode_steps_total` 与基类逐值相同。
* **逐位等价**：`spec_enabled=True` + 草稿 100% 命中（`ScriptedProposer`）时，输出 token 序列、
  `finish_reason`、`completion_tokens` 与逐 token 路径完全相同，且**步数更少**——后者才排除了
  「静默 fallback 也能过」的假阳性。

> ⚠ **不提速声明**：本轮的形态 A（`ScriptedProposer`）草稿来自已知答案，**不产生任何加速**，
> 存在的唯一目的是让「验证 + 回填」被严格证明等价。形态 B（n-gram）是唯一能真提速的档，
> 但只对高重复性输出有效。方案 §4.5 的 300 TPS 仍取决于数据面的 1B-Q4 草稿前向与拒绝采样。

### 第八轮（P7）：采样面——精确拒绝采样（方案 §4.5.4）

**这一轮补的是 P5/P6 留下的一道结构性缺口。** P5/P6 对任何 `temperature > 0` 的请求一律
`k = 0`（链式验证的逐位等价只在贪心下成立），而真实 chat 流量几乎全是 `temperature = 0.7`
——也就是说**整条推测解码链路对绝大多数生产请求从未生效**。

| 产物 | 位置 | 规模 | 作用 |
|---|---|---|---|
| 采样面 | `deepinfer/engine/spec_sample.py` | 292 行 | `filtered_probs`（logits → target 采样分布 p）/ `sample_chain`（精确拒绝采样）/ `TorchRng`、`SeededRng` |
| `plan_k` 责任开关 | `deepinfer/engine/spec_decode.py` | 321 行（+11） | `allow_sampling: bool = False`；置于 `remaining < 2` 判据之前 |
| 调度器采样分支 | `apps/spec_paged_scheduler.py` | 634 行（+52） | 单一构造参数 `spec_sampling` 同时打开计划侧与验证侧；`spec_rng` 可注入 |

**算法**（`q = δ_d`，即确定性提案器）：以概率 `p(d)` 接受草稿 d，否则从 `norm(p 去掉 d)`
采一个纠正 token。于是 `P(X=d) = p(d)`、`P(X=y) = (1−p(d))·p(y)/(1−p(d)) = p(y)`，输出
**严格等于 p**。多位置逐位串行，某位被拒即补纠正 token 并停止；全接受则补 bonus。

> ⚠ **接受概率必须是 `p(d)`，不能是 `min(1, p(d)/q(d))`**。后者的前提是「先以 q(d) 概率
> 抽到 d」，而这里 d 是确定性给出的，到达接受判定的概率恒为 1。写成 `min(1,p/q)` 在
> `q = δ_d` 下等于「全接受、零纠正」，分布完全等于草稿分布且**不报错**。
> 真接上 1B 草稿模型时须换成**双分布**版本（`x ~ q`，`min(1,p(x)/q(x))` 接受，被拒从
> `norm((p−q)⁺)` 重采）——那是另一个函数，**不是给本函数加参数**。

**为什么 `spec_sampling` 是一个开关而不是两个**：只开计划侧（`plan_k` 放行但验证仍用
argmax）→ 分布有偏且不报错；只开验证侧（走 `sample_chain` 但 `plan_k` 仍返 0）→ 永远
k=0、静默无效。两种都是「看起来配好了，实际不对」，故计划侧与验证侧读**同一个字段**。

**收益量级（别当 2x 上报）**：确定性提案器下接受率 ≈ p(d)，而 p(d) 在 `top_k=50` 的分布里
通常只有 0.1~0.4。单请求 decode 是带宽瓶颈，一次吃 k+1 个 token 的前向 ≈ 一次吃 1 个，
故每步产出期望 `≈ 1 + α + α² + …`，α=0.2 / k=8 时约 **1.25 token/前向**。真正的量级仍
来自 1B-Q4 草稿模型（α 可到 0.7+）与高可抄写性负载。

复现（输出即上述数字）：

```bash
cd X:/DeepInfer-ECS
PY=C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe
$PY -m pytest tests/engine/test_spec_sample.py -q                                # 21 passed
$PY -m pytest tests/apps/test_spec_paged_scheduler.py -q                         # 19 passed
$PY -m pytest tests/engine/test_spec_sample.py tests/engine/test_draft_policy.py \
              tests/engine/test_spec_decode.py tests/apps/test_spec_paged_scheduler.py \
              tests/apps/test_paged_scheduler.py -q                              # 94 passed
$PY -m pytest tests/ -q   # 4 failed, 324 passed, 94 skipped, 6 errors（失败项见 HANDOFF_P7 §8）
```

**25 条新用例的分布**（21 + 4）：`test_spec_sample.py` 21 条 = `filtered_probs` 4 +
`sample_chain` 11 + 随机源 6；`test_spec_paged_scheduler.py` +4 条 = 真进拒绝采样路径 /
不改贪心路径 / 分布喂入精确 / 输出不退化成确定性。

三条硬判据：

* **零回归**：贪心请求仍走 P6 的 `accepted_and_bonus`，`temperature == 0` 路径一个字符未改；
  基类 11 个老用例全绿。`plan_k` 新参数默认 `False`，P6 的 43 条控制面用例逐条不变。
* **真的进了拒绝采样**：脚本草稿全错（断言 `12 not in script`）→ `sampled_steps > 0`、
  `drafted_tokens > 0`、`accepted_tokens == 0`，且输出**纠正回**贪心序列（T=0.7 下 p 是
  one-hot）。
* **喂进去的 p 就是 target 的 p**：用 `_LogitProbe` 取基线在逻辑位置 1 看到的 logits 算
  `expected`，monkeypatch `filtered_probs` 抓第一次调用，断言 `allclose(atol=1e-5)`。

> **为什么不做端到端直方图对拍**：这个测试台的桶跨约 40 个 token、n 只有 64，实测
> `TVD(base, base) = 0.5`（两条**同分布**的 honest 路径互比就有 0.5），`TVD(base, spec) = 0.672`
> ——噪声底比任何有意义的阈值都大，那种测试只会随机红绿。所以把证明**拆开**：
> `sample_chain` 给定 p 时的精确性由 1e5 次逐桶对拍钉死（纯 CPU、纯函数），调度器侧只需
> 证明「喂的是 target 的 p」。两条都确定性。

> ⚠ **一处口径更正**：`HANDOFF_P6.md` §1 候选表把「拒绝采样」归为「属数据面」，不准确。
> 拒绝采样是**纯控制面算法**，本轮 292 行里没有一行 kernel。真正属数据面的是「让 1B 草稿
> 模型的前向跑起来」（形态 C）。

### 第九轮（P8）：双分布拒绝采样（方案 §4.5.4 的通用式）

**这一轮补的是 P7 自己标出的那个「零加速」缺口。** P7 的 `sample_chain` 只对
`q = δ_d`（确定性提案器）成立；真接上 1B 草稿模型后，草稿 token 是**从分布 q 采样**
得到的，此时 `p(d)` 不是正确的接受概率——正确式子是 `min(1, p(x)/q(x))`，被拒后从
`norm((p−q)⁺)` 重采。P7 §3.3 已把结论写死：「那是另一个函数，**不是给本函数加参数**」。
本轮就是那个函数。

| 产物 | 位置 | 规模 | 作用 |
|---|---|---|---|
| 双分布采样面 | `deepinfer/engine/spec_sample.py` | 442 行（+150） | `sample_chain_two_dist` + `_pad_to` / `_common_support` 两个内部辅助 |
| 双分布精确性用例 | `tests/engine/test_spec_sample.py` | 567 行（+239），21 → **29** | 新增整节「双分布精确性」8 条 |
| 变异检验 | `tests/engine/mutation_check_spec_sample.py` | 178 行（新增） | 5 条语义变异，对齐 `aether/specdecode/` 的既有惯例 |

**算法**（`x ~ q`）：先按 q 采出草稿 token x，以 `min(1, p(x)/q(x))` 接受；被拒则从
`norm((p−q)⁺)` 重采一个纠正 token 并停止。多位置逐位串行，某位被拒即补纠正 token 收尾；
全接受则补 bonus（bonus 取 **target** 的第 `len(tokens)` 位，不是 draft 的）。

正确性只靠一行恒等式对消：

```
P(拒绝) = 1 − Σ_y min(p(y), q(y)) = Σ_y (p(y) − q(y))⁺
⇒ P(X=y) = min(p(y), q(y)) + (p(y) − q(y))⁺ = p(y)
```

> ⚠ **这两个量必须来自同一个表达式**。实现里 `Σ min` 不单独算：接受分支用的
> `min(1, p/q)` 与残差分支用的 `clamp(p − q, min=0)` 必须指向同一组 p、q 张量，且残差
> 的归一化分母由残差自己求和得到（`total = residual.sum()`），不能另算一个
> `1 − Σmin`。若两处口径不同（哪怕只是 float32 与 float64 之差），对消就不精确成立，
> 分布会偏一点点，**且没有任何断言会红**。

**δ 是双分布的特例，这一条比「两个函数都留着」更重要**：取 `q = δ_d`，则 `q(d) = 1`、
`min(1, p(d)/q(d)) = p(d)`、`(p − δ_d)⁺` 恰好是「把 p 在 d 位清零再归一化」——与
`sample_chain` 逐步同式。所以**同一随机源下两个函数的输出逐位相同**，这是可以断言的
事实（`test_two_dist_with_delta_draft_matches_sample_chain` 用 25 个 seed × 2 组断言
`tokens` 与 `m` 全部相等），不是「分布上差不多」。两种实现因此被钉在同一个语义上：
贪心 / δ 拒绝 / 双分布拒绝三条路互为对拍基准。

**两套归一化不能混用，两个方向都会静默失效**：

| | δ 版 `sample_chain` | 双分布版 `sample_chain_two_dist` |
|---|---|---|
| 到达接受判定的概率 | 恒为 1（草稿是给定的） | `q(x)`（草稿是采出来的） |
| 接受概率 | `p(d)` | `min(1, p(x)/q(x))` |
| 残差 | `norm(p 去掉 d)` | `norm((p−q)⁺)` |
| 接受率 | `p(d)` | `1 − TVD(p, q)` |

> 把 `p(d)` 用到 q 采样的草稿上 → 分布有偏，不报错。
> 把 `min(1,p/q)` 用到确定性草稿上 → `q = δ_d` 时 `min(1,1) = 1` → **全接受、零纠正、
> 采样温度失效**，同样不报错。这就是「必须是两个函数」而不是「加个参数」的理由。

**词表不一致是实测存在的缺陷，不是防御性代码**：目标 7B `vocab_size = 152064`，草稿 3B
`151936`，差 128 行（chat template 的 padding 槽位）。`_common_support` 把 (q, p) 都补零到
`max(len)`——**只补零、绝不裁剪**：裁剪会丢掉 p 在尾部 128 个 token 上的质量（真偏差）；
补零后「q 有质量而 p 为 0」的位置 `min(0, q) = 0`，那部分质量自动计入拒绝概率，正是通用式
要的行为。两个方向都测（q 短 p 长 / q 长 p 短）。`_pad_to` 在 `n > width` 时**抛异常**而不是
静默截断——静默截断会丢质量且不报错，和这一整节的病是同一个。

**收益量级（这才是形态 C 的算法前置）**：接受率的期望从 δ 版的 `p(d)`（`top_k=50` 的分布
里通常 0.1~0.4）变成 `1 − TVD(p, q)`，草稿越准越接近 1。α = 0.7 / k = 8 时每前向期望
产出 `1 + α + α² + … ≈ 3.3 token`，这才是方案 §4.5 想要的量级——**但前提是 q 真的来自
一个草稿模型**，本机目前给不出（见下）。

> ⚠ **形态 C 本机不可构建（实测，非估算）**：`NVIDIA GeForce RTX 3050 Laptop GPU,
> 4096 MiB`；7B-Mixed 3012 MB + 3B-W4A16 1970 MB = **4982 MB > 4096 MiB**。
> 单跑 7B-Q4（3757 MB）可以，再加任何草稿都超。「把草稿放 CPU」是陷阱不是退路：草稿预算
> `DRAFT_STEP_MS = 0.07 ms/步`，CPU 上 3B 前向慢两个数量级，省下的验证成本被草稿成本
> 吃掉，收益转负。仓库里也**没有第二个模型前向设施**（`runtime.py` 只有一个
> `self.model`，`_forward_logits` 单一入口，`ProposerFactory` 只有 `Ngram`/`Scripted`/
> `Null`；`qwen2_mixed_sm86.py` L878-931 的 CPU 卸载是**权重按层 offload**，不是跑第二个
> 模型）。所以 P8 交付的是**算法就绪**，不是**链路打通**。

复现（输出即上述数字）：

```bash
cd X:/DeepInfer-ECS
PY=C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe
$PY -m pytest tests/engine/test_spec_sample.py -q                                # 29 passed
$PY -m pytest tests/engine/test_spec_sample.py tests/engine/test_draft_policy.py \
              tests/engine/test_spec_decode.py tests/apps/test_spec_paged_scheduler.py \
              tests/apps/test_paged_scheduler.py -q                              # 102 passed
$PY tests/engine/mutation_check_spec_sample.py                                   # 5/5 红，退出码 0
$PY -m pytest tests/ -q   # 4 failed, 332 passed, 94 skipped, 6 errors（失败项同 P7，见 HANDOFF_P7 §8）
```

**8 条新用例的分布**：δ 对拍 1（25 seed × 2 组，逐位相等）+ 边缘与接受率 1（5 万次）+
残差落点 1（`(p−q)⁺` 只在一处非零）+ 相同草稿全接受 1（`m == 1` 600 次，确定性断言）+
词表补零 1（双向）+ q 支撑外 1（`q[d]=0` 时 `m` 必须为 0）+ bonus 来源 1 +「草稿用完
不许退化成 δ」1。

三条硬判据：

* **δ 特例逐位相同**：`q = δ_d` 时两函数的 `tokens` 与 `m` 必须**逐个相等**（不是分布
  相近）。这条把 P7 与 P8 钉在一起，任一实现漂移都会红。
* **边缘仍是 p 且接受率对得上**：5 万次采样，草稿用**另一个独立种子**的 rng 抽；实测边缘
  最大偏差 **0.00192**（容差 0.012，6.25× 余量），接受率 **0.60186**（手算期望 0.6）。
* **变异 5/5 全红**：接受概率退化成 `p(d)` / 残差退化成 `p 去掉 d` / bonus 取
  `draft_probs` / 词表静默截断（`min` 而非 `max`）/ 缺 q 时退化成 δ——五条全部被抓到，
  退出码 `0`（= 漏网数）。**没有这一条，那 8 个用例只是「跑绿了」**：这条函数的四件事改错
  任意一件都不报错，只是在常见例子上偏移恰好为 0。

> 本轮的 `m` 有一处语义陷阱：**输出对不代表接受对**。被拒后从残差重采，可能恰好抽回同一
> 个 token，序列看起来「这步没被拒」，但 `m` 必须为 0。`m` 是喂给 `policy.record` 的加速率
> 分子，把纠正算成接受会让 α 虚高 → k 被调大 → 实际收益下降，且不报错。用例
> `test_two_dist_token_outside_q_support_is_never_accepted` 就是专门盯这一条的。

### 第十轮（P9）：Linux 落地

> 机器：`VM-0-17-ubuntu`，x86_64，**2 vCPU / 1967 MB RAM / 无 GPU**；Go 1.27.0；
> Aether 0.3.0（`~/aether/bin/aether`）；Python 3.12.3（无 torch）。

**这一轮不加新模块。** 目标是把 P1–P8 的 22 个脚本原样搬到 Linux：**同一份基准 JSON
（一个字节未改）、断言数一条不少、`fail=0`**，并且改动不能让 Windows 侧反过来变红。
被测实现（`*.ae` 里的非测试模块）也一个字节未改——落地问题全在测试脚本、脚手架和 Aether 本身。

**Linux 基线：pass=13671 fail=0**（实测，2026-11-27）：`cd ~/DeepInfer-ECS/aether && ./run_tests.sh`
（无参数，`AETHER_BIN` / `AETHER_LIB` 均未设置）→ **脚本 22 个，`pass=13671 fail=0`，退出码 0，用时 51 s。**
这是重编编译器（§二 表最后三行）之后的终验，其中 18 个脚本是新编译器第一次编译；重编前同样的命令
是 83 s、结果相同。跑完源码树里没有留下 `E:` 目录、`.orig` 或 `__pycache__`。
22 个脚本的逐脚本断言数与 Windows 记录逐个相同（P5 起的全量 13671）：

```
core/test_attrdict.ae                  ---- pass=43 fail=0
ecs/test_controller.ae                 ---- pass=19 fail=0
ecs/test_controller_trace.ae           ---- pass=102 fail=0
ecs/test_ecs_core.ae                   ---- pass=97 fail=0
ecs/test_transport.ae                  ---- pass=87 fail=0
ecs/test_worker_pool.ae                ---- pass=53 fail=0
engine/test_engine_type.ae             ---- pass=34 fail=0
engine/test_metrics.ae                 ---- pass=14 fail=0
moe/test_expert_worker_pool.ae         ---- pass=877 fail=0
moe/test_gguf_index.ae                 ---- pass=1708 fail=0
moe/test_gguf_split.ae                 ---- pass=156 fail=0
moe/test_gguf_table.ae                 ---- pass=959 fail=0
moe/test_layout.ae                     ---- pass=32 fail=0
moe/test_memory_backend.ae             ---- pass=188 fail=0
moe/test_olmoe_spec.ae                 ---- pass=455 fail=0
moe/test_span_index.ae                 ---- pass=47 fail=0
quantization/test_formats.ae           ---- pass=64 fail=0
quantization/test_pyrepr.ae            ---- pass=33 fail=0
specdecode/test_draft_policy.ae        ---- pass=169 fail=0
test_environ.ae                        ---- pass=1204 fail=0
test_model_spec.ae                     ---- pass=7126 fail=0
test_qwen2_config.ae                   ---- pass=204 fail=0

==============================================
脚本 22 个，断言合计 pass=13671 fail=0
全部通过
```

#### 落地时实测到的问题

CLAUDE.md §5 列了前三类；全量回归第一次真跑起来以后又冒出后面六类（落地前只有
`test_gguf_index.ae` 被单独跑过）。

| # | 问题（实测） | 落地前的表现 | 处理 |
|---|---|---|---|
| 1 | 13 个测试脚本 + `ecs/_probe_bits.ae` 硬编码 `X:/DeepInfer-ECS/...` 读基准（CLAUDE.md 记为 15 个，实数 **14** 个） | 13 个脚本全部启动即 `FileNotFoundError: 文件不存在：X:/DeepInfer-ECS/...`，退出码 1、无汇总行（用改前的二进制跑改前的原文件，逐个实测） | 统一改成 `HERE = os.dirname(os.path.abspath(sys.argv[0]))` + `os.join(HERE, ...)`；`engine/test_engine_type.ae` 的基准由根目录 oracle 写在 `aether/` 根，用 `os.dirname(HERE)`。现在 `grep -rln "X:/DeepInfer-ECS" --include=*.ae .` 只剩 `_archive/` 里 3 个历史探针 |
| 2 | `run_tests.sh` 默认 `E:/Aether/bin/aether.exe` / `E:/Aether/assets/lib` | 不设环境变量就 22 个全是「无汇总行（退出码 127）」 | 默认改为 `$HOME/aether/bin/aether` / `$HOME/aether/assets/lib`（后者 0.3.0 已不读，留作兼容）；开跑前检查二进制可执行，找不到直接一句话退出 |
| 3 | `moe/test_gguf_index.ae` 17 条路径断言 | `pass=1691 fail=17` | 见下「比较口径」 |
| 4 | **新发现** `moe/test_gguf_split.ae` 17 条路径断言（同一根因；其中 4 条 discover 报错存的是带反斜杠的原串） | `pass=139 fail=17` | 同上 |
| 5 | **新发现** `quantization/test_formats.ae` 13 条报错文案：基准是 `{ROOT}\name`（Windows pathlib），根已占位、只剩分隔符不同 | `pass=51 fail=13` | 比对前把 `{ROOT}` 之后路径里的 oracle 分隔符换成本机分隔符 |
| 6 | **新发现** 4 处硬编码 `E:/Temp/13567/...` 临时目录：`ecs/test_controller.ae`、`ecs/test_controller_trace.ae`、`quantization/test_formats.ae`、`ecs/dump_prom.ae` | 断言是绿的，但 **Linux 上这是相对路径**：从 scratch 目录跑时实测在 cwd 下建出了 `E:/Temp/13567/ae-ecs-test/` 与 `ae-formats/`；经 `run_tests.sh` 跑就会建进 `aether/` 源码树，`test_formats` 还会先 `os.remove` 它 | 改 `os.join(os.tempdir(), <原子目录名>)`（Windows 上即 `%TEMP%`）。轨迹里只记 `load_profile` 的布尔结果、消息比对前把根换成 `{ROOT}`，所以换位置不动任何断言 |
| 7 | **新发现** 4 个常驻变异脚本硬编码 `E:/Aether/bin/aether.exe` | 变异检验在 Linux 上跑不起来 | 与 `run_tests.sh` 同一套：`AETHER_BIN` / `AETHER_LIB` 环境变量优先，缺省 `~/aether/...` |
| 8 | **新发现（Aether 缺陷）** 标准库 7 个模块级变量没写类型注解，任何类的 `__init__` 里一读 `os.path.sep` / `sys.argv` 就报误导性的「模块 os.path 中没有 'sep'」 | 写 M6 变异时撞上（`GGUFIndex.__init__` 里用 `os.path.sep`），编译失败 | 补类型注解 + 编译器报错改准 + 两条回归用例，重编（§二 表最后三行） |
| 9 | **新发现** `moe/mutation_check.py` 只有 `finally` 还原，没有 CLAUDE.md §6.3 要求的落盘备份 / 哨兵 / sha256；而 `aether/` 不在 git 里 | 被强杀（SIGKILL / OOM，这台机器只有 2 GB）后变异体无法回滚 | 补齐：变异前写 `gguf_index.ae.orig`、启动时发现残留备份先还原、开跑前核对全部锚点各出现 1 次、每次还原后比对 sha256、SIGTERM 转 `SystemExit`、声明集合全部先算好再动文件 |

#### 比较口径：改写基准，不在实测一侧剥根或折叠

CLAUDE.md §5.3 推荐「`norm()` 里剥根，只比 `aether/` 之后的部分」。照做会剩 2 条红：KeyError
的 `str()` 是 `repr(消息)`，Windows 路径的每个 `\` 被翻倍、再经 oracle 的 `_normed` 变成 `//`，
基准里是 `X://DeepInfer-ECS//aether//moe//_fixtures_gguf_index//ok.gguf`——剥根之后仍是
`//moe//`，对不上 Linux 的 `/moe/`。再补一刀「把 `//` 折叠成 `/`」能全绿，但两刀合起来就弱化了断言：

| 若实现改错成…… | 剥根 + 折叠 | 本轮口径 |
|---|---|---|
| 回显的路径分隔符写重（`a//b`，POSIX / Windows 都照样打得开） | **看不见** | 17 条全红（变异 M6） |
| 回显成相对 cwd 的相对路径（照样打得开） | **看不见** | 17 条全红（变异 M7） |
| Windows 上 KeyError 少做一次反斜杠转义 | **看不见** | 2 条红（改前就有的判别力，保住了） |

本轮口径：**比对前把基准里 oracle 机器上的夹具路径改写成「原版在本机上会打印的样子」，实测一侧原样
（只做原有的 `norm`），逐字节比。** 核心是一个 26 行（含 docstring）的
`relocate(text, old_dir, old_sep, new_dir, new_sep)`：`old_dir` 整体换成 `new_dir`，其后每段
「`old_sep` + 路径分量」换成「`new_sep` + 同一分量」（分量字符集 `[A-Za-z0-9._-]`）；路径以外的文字
一字不动——`test_formats` 里的 `HF/GPTQ/AWQ` 不跟在根后面，就不会被当成路径。三种呈现各按两侧
机器的真实呈现改写：

| 呈现 | 出现在 | oracle 侧（Windows 生成） | 本机侧 |
|---|---|---|---|
| `norm` | `.path`、GGUFError / FileNotFoundError 文案、分片路径列表、open 报错 | `X:/DeepInfer-ECS/aether/moe/_fixtures_*` + `/` | `norm(FIX)` + `/` |
| `repr` | `test_gguf_index` 的 2 条 KeyError | `X://DeepInfer-ECS//…` + `//` | `norm(repr(FIX))` + `norm(repr(os.path.sep))` |
| `raw` | `test_gguf_split` 的 4 条 discover 报错原串 | `X:\DeepInfer-ECS\…` + `\` | `FIX` + `os.path.sep` |

oracle 的夹具目录**从基准本身反推**（`tensors.<tag>.path` 去掉 `/<tag>.gguf`；
`discover.plain_file.ok[0]` 去掉 `/d_plain/plain.gguf`——非分片文件原样返回），oracle 的原生分隔符
由这个目录的形态判定（以单个 `/` 起头即 POSIX，否则 Windows）。所以**基准将来在哪台机器上重生成
都成立**，Windows 上换个盘符 / 目录检出也成立——P9 之前那份比较在 Windows 上换个检出位置同样会红。

#### 验收（三层，全部 Linux 实测）

1. **结论对**：22 脚本 `pass=13671 fail=0`。`test_gguf_index` 1708 条、`test_gguf_split` 156 条的
   **标签集合与改前逐条相同**（`diff` 为空），状态变化的恰好是那 17 + 17 条 FAIL → OK，别的一条没动。
2. **Windows 侧不变红**：把三个测试里的 `relocate` / `localize` 原样抽出来（只把 `FIX` /
   `os.path.sep` 换成可注入的值），喂全部 64 条带路径的基准串（17 + 34 + 13），结果与独立的 Python
   推导逐条比对：模拟 Windows 原检出位置 `X:\DeepInfer-ECS` → **64/64 恒等**（改写结果与基准原串
   逐字节相同）；模拟换位置检出 `D:\work\DI` → 51/51 与推导相同（`test_formats` 的根本来就是占位符，
   不参与）；模拟 Linux → 64/64 相同。原位置恒等意味着 Windows 上的比较与改前逐字节是同一个。
   例：换位置检出时 KeyError 那条改写成 `"GGUF tensor 'nope' was not found in
   D://work//DI//aether//moe//_fixtures_gguf_index//ok.gguf"`，正是 Python 在那台机器上打印、再经
   `_normed` 的样子。
3. **变异命中**：`moe/mutation_check.py` 七个变异，失败标签集合与**由基准独立推导**的声明集合完全相等：

   | ID | 变异 | 声明 | 实测 | 判定 |
   |---|---|---|---|---|
   | M1 | `byte_shape` 末维少乘 `block_size` | 98 | `pass=1610 fail=98` | 集合相等 |
   | M2 | 删掉 alignment 的 2 的幂次校验 | 3 | `pass=1705 fail=3` | 集合相等 |
   | M3 | rank 上界 8 → 16 | 1 | `pass=1707 fail=1` | 集合相等 |
   | M4 | 报错文案 invalid → refused | 4 | `pass=1704 fail=4` | 集合相等 |
   | M5 | `data_start` floor 对齐 | 354 | `pass=1354 fail=354` | 集合相等 |
   | **M6** | `GGUFIndex` 入口把路径分隔符写重（`a/b` → `a//b`） | 17 | `pass=1691 fail=17` | 集合相等 |
   | **M7** | `GGUFIndex` 入口把路径改成相对 cwd 的相对路径 | 17 | `pass=1691 fail=17` | 集合相等 |

   M1–M5 与 P3 在 Windows 上的记录**一字不差**——说明改比较口径没有碰到别的断言。全程 43 s；
   实现文件还原后 sha256 `5b930303ff4de729…` 与改前一致，落盘备份已删，复跑 `pass=1708 fail=0`。
   这一次还顺带演练了「残留备份」那条路径：上一次（M6 首轮）因为编译失败中途抛错，按设计留下了
   `gguf_index.ae.orig`，本次启动时检出、先用它还原再继续。

   M6 / M7 是本轮为新口径加的护栏，声明集合由 `declare_path_echo` 从基准推出：凡含夹具目录名的
   基准串都映射到读它的那条断言，最后与「整份基准里含夹具路径的字符串总数」对账，映射漏一处就报错，
   不会悄悄少声明。另外三个常驻变异脚本在 Linux 上复跑（它们盯的三个测试本轮只改了基准路径那一行）：
   `engine/mutation_check_engine_type.py` **5/5**、`moe/mutation_check_span_index.py` **8/8**、
   `specdecode/mutation_check_draft_policy.py` **11/11**，与 Windows 记录相同；三个被改写的实现文件
   跑完后 sha256 与跑前的独立备份一致。

#### 留给后续的（本轮发现、未动）

* `oracle_environ.py`、`moe/oracle_memory_backend.py` 的 `DEEPINFER_ROOT` 缺省仍是 `X:/DeepInfer-ECS`
  （可用环境变量覆盖），`ecs/oracle_controller.py` 的 profile 路径仍是 `E:/Temp/13567/...`。本轮不需要
  重生成基准，故没动；在 Linux 上重跑这几个 oracle 前要先改。
* `quantization/test_formats.ae` 的汇总行打在 `_extra_checks` **之前**、`run_all()` 的返回值也被丢弃：
  那 3 条附加检查若失败，汇总行仍是 `fail=0`、退出码仍是 0，`run_tests.sh` 会判绿。目前 3 条都是 OK，
  基线不受影响；这是 P9 之前就有的口子，与路径无关，没有顺手改。
* Python `GGUFIndex` 的 `Path()` 规范化与 Aether 版存原串的潜在分叉（§二 P9 坑位）。

复现（Linux，输出即本节数字）：

```bash
cd ~/DeepInfer-ECS/aether
./run_tests.sh                                    # 22 脚本 / pass=13671 fail=0
python3 moe/mutation_check.py                     # M1–M7 集合全部相等，退出码 0
python3 engine/mutation_check_engine_type.py      # 5/5
python3 moe/mutation_check_span_index.py          # 8/8
python3 specdecode/mutation_check_draft_policy.py # 11/11
cd ~/aether && go test ./compiler/ -run 'TestErrors|TestRun'   # 含 P9 两条回归用例
```

### 第十一轮（P10）：spec_decode 控制面（P6 的 Python 生产版 → Aether）

P5 的 `draft_policy.ae` 是一颗纯逻辑核；P6 在 Python 侧把它接成调度器 decode 循环要用的积木
`deepinfer/engine/spec_decode.py`（P7 后 321 行）。本轮把这一层移到 Aether，P5–P8 的算法核在两种
语言里才都成了闭环。

> 源文件：`deepinfer/engine/spec_decode.py`（12970 B）与 `deepinfer/engine/draft_policy.py`
> （14525 B）都是 P6 在 Windows 工作树上新建的，公开仓库与 P9 拷来的 `aether/` 里都没有；本轮由用户
> 从 X 盘原样拷到本机同一相对路径（连同 `tests/engine/test_spec_decode.py`、`test_draft_policy.py`）。
> 四个文件在 git 里是未跟踪状态，**没有 `git add`**。基准 `meta` 记了两个源文件的 sha256
> （`b0183d61…` / `1a0c3fed…`）。

| 模块 | Aether 实现 | Python 基准 | 断言 |
|---|---|---|---|
| 推测解码控制面（`match_prefix` / `plan_k` / `resolve_tier` / `plan_batch_km1` / 三个提案器 + 协议 / `ProposerSet` / `accepted_and_bonus`） | `aether/specdecode/spec_decode.ae` | `deepinfer/engine/spec_decode.py` + 生产版 `draft_policy.py`（`oracle_spec_decode.py` 直 exec 原文） | **5749 / 5749** |

**全量回归（Linux，`./run_tests.sh` 无参数、无环境变量，实测 2026-11-27）：脚本 23 个，
`pass=19420 fail=0`，退出码 0**（P9 的 13671 + 本轮 5749；其余 22 个脚本的逐脚本数字一条未动，
`test_draft_policy.ae` 在修正后仍是 169）。跑完源码树里没有留下 `.orig` / `__pycache__`。

#### 基准怎么来的

* `oracle_spec_decode.py` 按文件路径加载两个原版文件（`importlib` 的 `exec_module` 就是对原文
  `exec`），`sys.modules` 里只放 `deepinfer` / `deepinfer.engine` 两个**空的命名空间包**，
  `deepinfer/engine/__init__.py`（会拖进 torch）根本不执行。两个被测文件本身不 import torch，所以
  **一个桩都没装**；脚本末尾断言 torch 从未被导入。重跑两次输出逐字节相同（782846 B）。
* 用之前先确认拷来的就是 P6 验过的那份：不装 pytest、不装 torch，把两份 pytest 里的 43 个
  `test_*` 函数逐个调起来（占位命名空间包 + 一个只提供 `skip` / `raises` 的 pytest 替身），
  **43/43 通过**，与 P6 记录的「43 passed」一致。

5749 条按段分解（标签的段名，`mutation_check_spec_decode.py` 按它判影响面）：

| 段 | 条数 | 覆盖 |
|---|---|---|
| `const` | 13 | 再导出的 `DOMAIN_GENERAL` / `DOMAIN_CAP`（含未知域 → 0）与 TIER / DOMAIN 取值 |
| `mp` | 144 | `match_prefix`：12 × 12 列表笛卡尔积（空、等长、草稿更长、负数、2⁶²） |
| `pk.gate` | 288 | 温度闸门 × `allow_sampling`：`0.0` / `-0.0` / `0.7` / `5e-324` / `1e-300` / `-1.0` / `nan` / `±inf`，每格比结果 + 调用后公开状态 |
| `pk.mx` | 3600 | 6 种策略画像（fresh / warm@4.5 / warm@0.5 / warm@20 / cool / 构造 t_base=1.0）× 6 档（含未知档 7、-1）× 5 域（含未知域）× 10 种 remaining |
| `pk.tr` | 134 | 9 条带状态轨迹：迟滞、提前返回不碰状态（与对照组 5 vs 6）、裁剪不入状态、T_base 漂移、冷却边界（tick 31 仍冷、32 解冻）、档/域边界、构造 t_base + 采样开关 |
| `rt` | 130 | `resolve_tier`：5 域 × 13 个 α（含 `0.34999999999999997` / `0.7999999999999999` / `nan` / `±inf`）× 有无草稿模型 |
| `bk` | 12 | `plan_batch_km1` |
| `null` / `scr` / `ng` | 11 / 199 / 605 | 三个提案器：`ScriptedProposer` 4 份脚本 × 7 段历史 × 7 个 k + 输入 / 输出不别名；`NgramProposer` 8 份语料（含负 id 同频）× 5 阶 × 历史 × k + 增量观察 |
| `proto` | 5 | 协议判定：三个提案器为真；只有 `propose`、只有 `name` 的对象为假 |
| `pset` | 4 | `ProposerSet` 四个场景的调用日志与同一性（每请求新实例 / 钩子优先 / 钩子恒 None / 钩子恒命中） |
| `aab` | 578 | `accepted_and_bonus`：6 × 12 × 8 笛卡尔积，其中 26 条是原版的 `IndexError: list index out of range` 路径；+ 返回值不别名 |
| `e2e` | 26 | 三条驱动：完美脚本（pytest 末条的逐步展开）、n-gram 档全链路（无草稿模型，α 取 NGRAM 档统计，P6 §7.2）、草稿档全链路（有草稿模型 + 每步不同 step_ms） |

与原版的差异（都写在 `spec_decode.ae` 头注，均不改变可观测行为）：关键字专用参数 `*` 没有
（形参顺序照抄）；`Sequence` / `Iterable` 一律 `list[int]`（被调方本来就不保留调用方的列表，
`ScriptedProposer` 照原版在构造时逐个复制）；`@runtime_checkable` 协议 → 结构化接口
（`isinstance` ≡ `as?`）；`DOMAIN_CAP` dict → `domain_cap()`；`IndexError` 文案按 CPython 原文抛
（Aether 内建的越界文案是中文）。

#### 本轮最有价值的发现：P5 的 `draft_policy.ae` 有两处潜伏缺陷

新基准第一次跑出 **`pass=5579 fail=170`**，`spec_decode.ae` 本身一条没错——170 条全落在它调用的
`draft_policy.ae` 上，而 P5 的 169 条断言与 11 个变异都没抓到：

| 缺陷 | 原版 | P5 的 Aether 版 | 新基准里红几条 |
|---|---|---|---|
| `k_for` 不看当前 `t_base` | `best_k(alpha, cap, self.t_base)`、`tps(alpha, k, self.t_base)`；`record` 一直用 `step_ms` 的 EWMA 改 `t_base` | `p_step_ms` / `tps` / `best_k` 没有 `t_base` 形参，恒用常数 4.5 | 138（pk.gate 28 / pk.mx 99 / pk.tr 11） |
| n-gram 同频决胜的哨兵 | `best_tok is None` | `best_tok < 0`：负 token id 让同频比较走错分支（`{-2: 1, 3: 1}` 原版取 -2，Aether 取 3） | 32（ng） |

* **170 是事先预测的，不是事后数的**：写 Aether 侧之前，先把两种缺陷分别「补进」Python 版
  draft_policy、在内存里重建整份基准、与落盘基准逐叶比对，得到 138 + 32 = 170 处会变，分段也
  对得上；Aether 侧第一次跑的 170 条 FAIL 与之**逐段相同**。
* **P5 为什么没红**：P5 轨迹的 `step_ms=5.58` 确实让 `t_base` 漂离了 4.5，只是没有翻转任何一次
  k 的选择；P5 的 n-gram 用例全是正 id。网格扫 504 种 `record` 序列（8 种 step_ms × 7 种接受率 ×
  3 域 × 3 种长度），46 种会让两版 `k_for` 第一次调用就给出不同的 k（例：`step_ms=0.5` 记 3 次 → `t_base=2.548`、α=0.5，原版 k=2，P5 版 k=3）——生产里
  `step_ms` 是实测步耗时，偏离 4.5 是常态。
* **修法**：`p_step_ms` / `tps` / `best_k` 补回与原版同签名的可选形参，`k_for` 传 `self.t_base`；
  同频决胜改用显式 `have_best` 标志。`draft_policy.ae` 头注新增「三、P10 的两处修正」。
* **修完不伤旧基准**：`test_draft_policy.ae` 仍是 **169 / 169**（基准本来就出自用 `t_base` 的
  oracle，修正只是让 Aether 更贴它）；`mutation_check_draft_policy.py` 仍 **11/11**，且每条变异的
  `pass/fail` 与修正前**逐条相同**。其中 3 条变异的锚点正落在改动的行上（`p_step_no_draft_cost` /
  `hysteresis_disabled` / `ngram_freq_tie_high_id`），已按原语义同步改写并注明。
* 这两处修正由下面变异检验里的最后两条常驻变异钉住，不会回退。

#### 两条「差点没测到」的轨迹设计

* **提前返回不碰状态**：`plan_k` 在温度 / `remaining` 闸门处提前返回时**不调用** `k_for`，所以不会
  在策略里留下迟滞基准。初版轨迹两组（提前返回 vs 显式调过一次 `k_for`）结尾都是 3，根本区分不了；
  搜参后改成 GENERAL 域「4/4 ×2 再 2/4 ×1」，两组结尾分别是 **5 与 6**。正是这条轨迹让下面的
  `pk_remaining_lt1` 变异（`remaining=1` 不再提前返回、返回值仍被裁成 0）被**恰好 1 条**断言抓到——
  单次调用的 3600 格矩阵看不见它。
* **T_base 漂移**：同一个键上 `t_base` 再怎么漂，8% 迟滞都压得住（试了 12 种排程，没有一种切换），
  所以漂移轨迹每一步都换一个新位置、先记两次再**第一次**调用：`t_base` 从 4.5 一路降到 0.418、再升到 55.906（实测），
  k 随之 4→3→2→5；k_for 若忽略 `t_base`，这里每步都是 5。

#### 变异检验（常驻：`specdecode/mutation_check_spec_decode.py`）

判据比「fail > 0」更严：每条变异事先声明 `must`（这些段每段都必须红）与 `may`（红的段必须全在
其中），两组都由「测试哪一段调用了被改的函数、喂了什么输入」推出，不来自实测。少红 = 该语义没覆盖，
多红 = 隐藏耦合，都算不通过。脚本自带落盘备份（启动时发现残留先还原）、锚点哨兵、每次还原后
sha256 比对、SIGTERM 转 `SystemExit`。

**18 / 18 通过**（全程 65 s，两个目标文件还原后 sha256 与改前一致，落盘备份已删，复跑 5749 / 0）：

| 变异 | 改了什么 | must | 实测红段（条数） |
|---|---|---|---|
| `mp_starts_at_one` | `match_prefix` 从第 1 位起比 | mp, aab | mp 101 / aab 225 / e2e 14 |
| `mp_ignores_picks_len` | 只比到 `len(draft)`（草稿更长时越界） | mp, aab | mp 21 / aab 18 |
| `pk_gate_ge` | 温度闸门 `>` 写成 `>=` | pk.gate, pk.mx, pk.tr, e2e | pk.gate 16 / pk.mx 567 / pk.tr 55 / e2e 21 |
| `pk_allow_ignored` | `allow_sampling` 失效 | pk.gate, pk.tr | pk.gate 32 / pk.tr 3 |
| `pk_remaining_lt1` | `remaining=1` 不再提前返回（返回值仍是 0，只是留下了迟滞基准） | pk.tr | **pk.tr 1**（`early_return_no_state` 的结尾 5 → 6） |
| `pk_cap_off_by_one` | 裁剪上限少减 1 | pk.mx, pk.tr, e2e | pk.mx 204 / pk.tr 4 / e2e 2 |
| `pk_ngram_via_k_for` | NGRAM 档不补域上限、改走 `k_for` | pk.gate, pk.mx, pk.tr, e2e | pk.gate 56 / pk.mx 126 / pk.tr 4 / e2e 6 |
| `rt_forgets_1b` | 只降级 DRAFT_4B | rt, e2e | rt 41 / e2e 5 |
| `rt_ignores_model_flag` | 有草稿模型也降级 | rt, e2e | rt 45 / e2e 8 |
| `scr_off_by_one` | 脚本下标多 1 | scr, pset, e2e | scr 62 / pset 1 / e2e 18 |
| `ng_proposes_one_less` | 少要一个 token | ng, e2e | ng 195 / e2e 6 |
| `ng_default_order_2` | `order` 被覆盖成 2 | ng | ng 92 |
| `pset_hook_ignored` | 钩子结果被忽略 | pset | pset 2 |
| `aab_keep_is_budget` | budget 没给第 m 位留位置 | aab | aab 35 |
| `aab_empty_picks_unguarded` | 空 picks 不提前返回 | aab | aab 36 |
| `aab_bonus_from_draft` | 第 m 位取草稿而非 target | aab, e2e | aab 337 / e2e 26 |
| `dp_k_for_ignores_t_base` | **P10 修正之一放回去**（作用于 `draft_policy.ae`） | pk.gate, pk.mx, pk.tr | pk.gate 28 / pk.mx 99 / pk.tr 11（= 预测的 138） |
| `dp_ngram_minus_one_sentinel` | **P10 修正之二放回去**（作用于 `draft_policy.ae`） | ng | ng 32（= 预测的 32） |

没有一条变异在 `may` 之外的段红过（隐藏耦合 = 0），也没有一条漏掉 `must` 里的段。

> 首轮有 2 条判为 INVALID，暴露的是**测试**的缺口而不是变异写错：`mp_starts_at_one` 与
> `aab_bonus_from_draft` 让实现在 e2e 驱动 / 别名检查里抛 `IndexError`，而这两处调用没包 `try`，
> 异常一冒出来整套测试中断、没有汇总行，别的段也一起丢了。改成「异常记为本段每条断言的失败、
> 标签集合不变」后两条都变成可判定；绿的时候仍是 5749 条、标签集合与改前逐条相同。

#### 留给后续的（本轮发现、未动）

* `draft_policy.py` 比 oracle 多出的 `bucket_position`（调度器用、`spec_decode` 不用）没有移植，
  Aether 侧仍没有它。
* `apps/spec_paged_scheduler.py`（接线层，持有 torch 前向）与 `deepinfer/engine/spec_sample.py`
  （拒绝采样，torch 张量）属于 §三 的数据面 / 需重写数值路径那一档，本轮不动；本机也没有这两个文件。

复现（Linux，输出即本节数字）：

```bash
cd ~/DeepInfer-ECS/aether
python3 oracle_spec_decode.py                          # 重生成基准（幂等，782846 B）
./run_tests.sh specdecode                              # test_draft_policy 169 + test_spec_decode 5749
python3 specdecode/mutation_check_spec_decode.py       # 18/18 通过，退出码 0
python3 specdecode/mutation_check_draft_policy.py      # 11/11（锚点已随 P10 修正同步）
./run_tests.sh                                         # 23 脚本 / pass=19420 fail=0
```

### 第十二轮（P11）：model_probe（连同它延迟 import 的 hugging_face/config 与 V4.1 构建器）

`deepinfer/model_probe.py`（156 行，5103 B）看上去只依赖 `quantization.formats`——**这是个误判**：
`probe_model` 第二个 `try` 里有一行缩进 8 格的延迟导入
`from deepinfer.hugging_face import load_hf_model_config`（按 `^    (import|from)` 找依赖会漏掉它）。
`load_hf_model_config` 在 `hugging_face/config.py`（13638 B），它要：模型注册表
（`model_executor/models/__init__.py` 的 `_MODELS` 键）、qwen2 族委托 `model_spec.build_model_config`
（P2 已移植）、以及**完整的 deepseek_v41 构建器**（`_GPT_DEFAULTS` + 26 个关键字字段 + 注意力层表 +
MoE / DFlash / Engram / 视觉投影）。所以本轮实际移植的是 model_probe + config.py 的整条加载链，
torch 只出现在 `dtype` 的名字上（桩）。

| 模块 | Aether 实现 | Python 基准 | 断言 |
|---|---|---|---|
| 静态能力探测（GGUF 单文件 / 目录判定、config・manifest・tokenizer_config 读取、量化识别、加载报告与键序） | `aether/model_probe.ae`（185 行） | `deepinfer/model_probe.py` | ┐ |
| HF config 加载（架构注册表校验、qwen2 族委托 model_spec、deepseek_v41 构建器全树、`StopIteration` / `AssertionError` / `IndexError` 等原版异常） | `aether/hugging_face/config.ae`（538 行） | `deepinfer/hugging_face/config.py::load_hf_model_config` + 注册表 | ├ **2022 / 2022** |
| `str(Path(...))` / `.suffix` / `/` / `.parent` 的 POSIX 规则 | `aether/pypath.ae`（80 行） | CPython 3.12 `pathlib` | │ |
| JSON 值上的 Python 语义：`str` / `repr` / `bool` / `==`（跨 bool·int·float）/ `list()` / `int()` / `(x or [""])[0]` | `aether/pyvalue.ae`（245 行） | CPython 3.12 | ┘ |

> 基准：`oracle_model_probe.py`（512 行）**直接 import 原版** `deepinfer.model_probe` /
> `deepinfer.hugging_face`（走包的延迟 `__getattr__`）/ `deepinfer.model_executor.models.ModelRegistry`，
> 桩只有 torch 的三个 dtype 哨兵与 `torch.nn.Module`、`typing_extensions.Self`（复用 P1 的
> `quantization/oracle_formats.py` 装的 safetensors 桩）。夹具树（133 个探测输入）由 oracle 写进临时目录、
> 逐字节记入基准，Aether 侧在 `os.tempdir()/ae-model-probe` 下重建同一棵树，根换成 `{ROOT}` 比对。
> 原版四个文件的 sha256 前缀：`model_probe.py ac659cf2…`、`hugging_face/config.py 71711991…`、
> `hugging_face/__init__.py b3c060c9…`、`model_executor/models/__init__.py 05cf4472…`；**一个字节未改**。
> 基准 `expected_model_probe.json`：254745 B，sha256 `0f82e8435cd910df…`，重跑幂等。

断言分布（标签段 → 条数）：`registry 1`、`path 16`、`suffix 10`、`probe 1823`（133 个用例：键序一条 +
每键一条，或整条报错一条）、`tree 172`（51 个用例：`load_hf_model_config` 直调的结果树按顶层键逐个比，
或报错一条）。`probe` 各组：arch 264 / ds 416 / ct 231 / q 195 / man 154 / norm 93 / mt 91 / fam 84 /
qwen2 68 / cfg 64 / tok 64 / gd 48 / gg 39 / missing 6 / plain 6；`tree` 各组：ds 76 / fam 48 / qwen2 25 /
cfg 13 / arch 8 / mt 2。

**全量回归（Linux，`./run_tests.sh` 无参数、无环境变量，实测 2026-11-27）：脚本 24 个，
`pass=21442 fail=0`，退出码 0**（P10 的 19420 + 本轮 2022；其余 23 个脚本的逐脚本数字一条未动——
`test_formats` 64、`test_pyrepr` 33、`test_model_spec` 7126、`test_qwen2_config` 204 在它们的实现被本轮改过
之后照旧全绿）。Aether 自己的 `go test ./...`：`compiler` ok（384 s，含本轮新增的三个 golden 用例）、
`rttensor` ok；唯一的红是 P9 已记录的 `cmd/aether TestURIPath`（用例写死 `E:\`，干净 HEAD 上同样红）。

#### 本轮补库（Aether 缺什么补什么，`~/aether` 已重编）

起因是唯一一处首跑的分叉：`probe[cfg_bom]`。原版 `read_text(encoding="utf-8")` **保留** BOM、随后
`json.loads` 失败、`_read_json` 给 `{}`；Aether 的 `os.read_file` 会**悄悄去掉** BOM（`rt.ReadFile`
里一行 `TrimPrefix(…, "\uFEFF")`），于是解析成功、报告多出 7 个键。顺着查下去还有两层：
`os.read_file` 不校验 UTF-8（原版对坏字节抛 `UnicodeDecodeError`，而且**不被** `except (OSError,
JSONDecodeError)` 接住），Aether 的 `json.loads` 又会把字符串里的坏字节换成 U+FFFD 而不报错——
三件事叠在一起，「坏文件」在 Aether 侧会被当成好文件。

| 补了什么 | 为什么 |
|---|---|
| `os.read_text(path, encoding="utf-8")`（`rt.ReadText`） | `Path.read_text` 的可观测语义：`utf-8`（及别名）保留 BOM、`utf-8-sig` 去掉；严格 UTF-8，坏字节抛 `UnicodeDecodeError`，**出错区间、原因、文案**逐分支对应 CPython 的 `utf8_decode`（InvalidStart / InvalidContinuation1–3 / 截断），`byte 0xe4 in position 12` 与 `bytes in position 22-23` 两种写法都对；通用换行；编码名按 Python 规则规范化，未知名抛 `LookupError("unknown encoding: …")`。golden 用例 `30_read_text`：23 段字节 × 编码名的 52 行输出由 CPython 3.12 生成，逐字节相同 |
| prelude 加 `LookupError` / `UnicodeError(ValueError)` / `UnicodeDecodeError(UnicodeError)` | 与 Python 同名同层级，`except ValueError` 接住解码错误这件事因此与原版一致（`formats._read_json` 正是靠它区分「吞」与「不吞」） |
| `str.isprintable()` / `char.isprintable()`（`rt/printable.go`，新文件） | `repr()` 的判据。Go 的 `unicode.IsPrint` 与 CPython 的 `Py_UNICODE_ISPRINTABLE` 是同一条定义（L/M/N/P/S + ASCII 空格），但本机 Go 的表是 **Unicode 17.0**、CPython 3.12 是 **15.0**：全码位比对得出 90 段、10615 个码位（15.1–17.0 新分配）Go 认可打印而 CPython 不认，反方向为 0，这张差集表嵌在运行时里。golden `31_isprintable`：0..0x10FFFF（代理区除外）全部可打印区间 730 行，与 CPython 逐字节相同 |
| `str.pyrepr()`（`rt.PyReprStr`） | CPython 3.12 `unicode_repr` 逐字节：引号选择、`\t\n\r`、ASCII 控制符 `\xhh`、非 ASCII 不可打印字符按码位 `\xhh` / `\uhhhh` / `\Uhhhhhhhh`。golden `32_pyrepr`：14 个边界样例 + **全部码位逐个 repr 后拼接的 sha256** 与 CPython 相同。内建 `repr()` / `{x!r}` 仍是 Aether 自己的形态（双引号），没动 |

用上新库的移植层改动（行为对齐的修正，不是重构）：

* `model_probe._read_json`、`hugging_face/config.load_hf_model_config`、`quantization/formats._read_json`、
  `model_spec._read_text` 四处原版都是 `read_text`，全部从 `os.read_file` 改成 `os.read_text`。后两处是
  P1 / P2 的模块，带着同一个潜在分叉，只是它们的基准里没有 BOM 文件。
* `formats._read_json` 原来 `except ValueError` 包住读与解析，会把 `UnicodeDecodeError` 一起吞掉；改成
  读只接 `IOError`、解析只接 `JSONError`。`formats._safetensors_tensor_names` 改用 `os.read_bytes`（原版
  `safe_open` 读二进制）。这一处是防御性的：只有头长度的低 3 字节恰为 `EF BB BF`（头 ≥ 12.5 MB）才可观测，
  没有设用例、也没设变异。
* `pyvalue.repr_str`、`quantization/pyrepr._repr_str`、`model_spec._py_repr_str` 三份手写 repr 统一交给
  `str.pyrepr()`。旧的三份都只对 ASCII 正确：`model_spec` 那份连 `\x01` 都不转义，前两份对 C1 控制符 /
  U+2028 / U+00AD 原样输出。新增 4 个 `arch_*` 用例（引号、控制符、非 ASCII 不可打印、列表 repr）钉住它。

#### 变异检验（常驻：`mutation_check_model_probe.py`，28 / 28）

判据与 P10 相同（`fail > 0`、红段 ⊇ must、红段 ⊆ may），段取 `probe.<组>` / `tree.<组>` / `path` /
`suffix`。28 条里 6 条是把本轮修掉的缺陷原样放回去（三处 `read_file`、两处「不该吞解码错误」、repr
退回朴素引号），其余覆盖 GGUF 判定、glob 规则、manifest 前缀、`bool()` 语义、原子写报告、架构校验、
族分派、源层映射、`StopIteration`、lm head 占位、Python `==`、首字符、路径规范化、后缀规则。没有一条在
`may` 之外的段红过（隐藏耦合 = 0）。脚本自带落盘备份 / 哨兵 / sha256，跑完 5 个目标文件的 sha256 与改前一致。

> **首跑 26 / 28，两条判 FAIL，原因是我的推导漏了一个事实，而不是变异写错**：两条都在 must 里写了
> `probe.man`（`man_bad_utf8`），实测不红。追下去：`formats.detect_source_format` 用同一个严格编解码器
> **再读一遍** `manifest.json`（`formats.py:95`），所以 model_probe 这一层读不读、吞不吞，最后抛出的都是
> 同一条 `UnicodeDecodeError`。处理方式**不是**把声明改成实测值：
> ①「去 BOM / 不校验」那条，补了两个能分辨读者的用例——`man_bom`（BOM + deepinfer 格式）与
> `man_w4a16_bad_utf8`（deepinfer 格式 + 坏字节），deepinfer 分支在 formats 之前就返回，只有 model_probe
> 自己的那次读决定结果；补完后该变异在 man 组红 14 条。
> ②「吞解码错误」那条对 manifest 是**等价变异**（吞掉之后 manifest 变 `{}`、走到 formats、抛同一条错，任何
> 输入都观察不到），把 `probe.man` 从它的 must / may 里拿掉，理由写在脚本里该条变异的旁边。

#### 原版行为、按基准复刻、未改 Python（记录在案）

* **合法的 V4.1 配置在 `probe_model` 里永远报不支持**：`load_hf_model_config` 给 deepseek_v41 建的树没有
  `model_type` 键，`report.update({... "model_family": model_cfg.model_type ...})` 抛
  `AttributeError('model_type')`，被 `except Exception` 接住，报告是 `supported=False`、`reason="model_type"`。
  像是原版缺陷；`ds_full` / `ds_lean` / `ds_py_equality` / `ds_str_lists` 四个用例按原样钉住。
* 字典字面量 `report.update({...})` 自左向右求值，任何一处抛出则一个键都不写。Aether 侧先把值全部算完
  再写入；对上面这条 AttributeError 而言，「写一半」与「全不写」恰好观察不出差别（第一个求值的就是它），
  所以这条语义目前只被结构保证、没有被断言区分。

#### 留给后续的（本轮发现、未动）

* `json.loads` 对超出 float 范围的数（`1E400`）：Python 给 `inf`，Aether 抛 `JSONError`；JSON 里的孤立代理
  转义（`"\ud800"`）：Python 保留孤立代理，Aether（Go 字符串）给 U+FFFD。都在本模块的输入域之外。
* JSON 解码错误的**文案**两边不同（`JSONDecodeError: Expecting value: line 1 column 1 (char 0)` vs
  `JSONError: JSON 解析失败：…`）。只有直调 `load_hf_model_config` 喂坏 JSON 才看得到；`probe_model` 走不到
  （`_read_json` 先验过同一份文本），所以没有用例。
* 原版 `hf_path.read_text()` 不带编码，用区域设置编码；本机（以及 PEP 538/540 的 C locale 强制）是 UTF-8，
  Aether 侧按 UTF-8 写死。
* `pypath` 只有 POSIX 规则，没有在 Windows 上验证；`isprintable` / `pyrepr` 的差集表对应 CPython 3.12
  （Unicode 15.0），换 3.13（15.1）/ 3.14（16.0）当基准需要重新生成。
* Aether 其余按 Unicode 类别判定的方法（`isalpha` / `isdigit` / `isspace` / `isupper` …）直接用 Go 的表，
  与 CPython 3.12 有同样的版本差；本轮只修了 repr 要用的 `isprintable`。

复现（Linux，输出即本节数字）：

```bash
cd ~/DeepInfer-ECS/aether
python3 -I oracle_model_probe.py                       # 重生成基准（幂等，254745 B，sha256 0f82e8435cd910df…）
aether run test_model_probe.ae | tail -1               # ---- pass=2022 fail=0
python3 -I mutation_check_model_probe.py               # 28/28 通过，退出码 0
./run_tests.sh                                         # 24 脚本 / pass=21442 fail=0
cd ~/aether && go test ./compiler/ -run 'TestRun/(30|31|32)_' -v   # 三个新 golden 用例
```

### 第十三轮（P12）：longctx_suite（长上下文大海捞针题集）+ 四样 Python 兼容的标准库

§10 候选里按「依赖已覆盖、不碰 torch / 不可等价部分」挑的下一个模块。`deepinfer/longctx_suite.py`（275 行，12558 B）
本身只用标准库，唯一的项目依赖 `final_answer` 在 `moe/latent_reread.py` 里（那个模块顶层 `import torch`，其余函数都在
张量上）。但要做到逐字节一致，它用到的四样标准库语义 Aether 都没有，或者不一致：

* `random.Random(seed)`：39 根针的编号、变量名、深度全由它的随机流决定，Aether 的 `random` 是 Go 运行时的 PCG；
* `glob.glob(root/**/*.py, recursive=True)`：Aether 只有 Go 的 `filepath.Glob`，不认 `**`，点文件规则也不同；
* `open(..., errors="ignore")`：P11 的 `os.read_text` 只有 strict；
* `score()` 里的 `\b[A-Z]{5}\b` 与 `(?<!\d)\d{7}(?!\d)`：Python 的 `\w` / `\d` 是 Unicode 语义（中文字符算词字符、全角
  数字算数字），Go 的 RE2 是 ASCII 语义且没有环视。`final_answer` 的 `lower()` / `strip()` 也一样：Python 把 `İ`
  小写成两个码位、把 `\x1c`–`\x1f` 当空白。

| 模块 | Aether 实现 | Python 基准 | 断言 |
|---|---|---|---|
| 题集生成 / 文档拼装 / 打分（`build_suite`、`haystack_tokens`、`line_start`、`header_ids`、`document_hash`、`build_document`、`score`，常量全表） | `aether/longctx_suite.ae` | `deepinfer/longctx_suite.py` | ┐ |
| `final_answer`（只移这一个纯字符串函数；原模块其余部分是 §三 的数据面） | `aether/moe/latent_reread.ae` | `deepinfer/moe/latent_reread.py::final_answer` | ┘ **378 / 378** |

> 基准：`oracle_longctx_suite.py`（331 行）exec 原版 `longctx_suite.py`。`final_answer` 用 `ast` 从原版
> `latent_reread.py` 里摘出函数节点单独 exec，再装成桩模块 `deepinfer.moe.latent_reread`；两份原文都是原样执行，没有转写。
> 分词器是注入的（生产里是 HF tokenizer），两边用同一个字节级替身 `ByteTok`：GPT-2 的 `bytes_to_unicode` 片段，所以
> `"\n"` 是 `"Ċ"`；再加 4 条贪心合并，让片段可以**以 Ċ 结尾**而不等于 Ċ，这正是 `line_start` 判据的边界。夹具树覆盖：
> CRLF、BOM、坏 UTF-8（`errors="ignore"`）、中文与全角、空的 `__init__.py`、点文件 / 点目录、两种
> `site-packages` 路径形态、名为 `x.py` 的目录、指向包目录的符号链接、只有目录 / 没有 .py / 不存在的根。原版两个文件的
> sha256 前缀 `longctx_suite.py e8178c44…`、`latent_reread.py 5b514174…`，**一个字节未改**；基准 189781 B，sha256
> `5137fb60da8d85b6…`，重跑幂等。

断言分布：`const 8`、`header 1`、`hash 4`、`suite 27`（9 个种子，含负数、2³¹−1、2⁴⁰ × 计数 / 针 / 题）、`haystack 21`
（两种根形态 × 9 个 count，含 0、一遍长度 ±1、绕回两遍、负数；外加 3 个无源的根）、`line_start 51`、`doc 15`
（5 篇：两种 target、正文长度为负、恰好为 0）、`score 216`（5 种题 × 43 条答案 + 题面）、`final_answer 35`。

原版里按基准复刻、没有改的几处行为（都钉在用例里）：

* `final_answer` 拿**小写串**里的下标切**原串**：`"İİAnswer: 4444444 tail"` 会得到 `"444444 tail"`，少一位。
* `haystack_tokens(count<0)` 走 Python 负下标：`ids[:count]` 取第一个文件去掉末尾 |count| 个 token，然后立即返回。
* `build_document` 在正文长度为负时，文档比 target **长**（1500 → 1981），所有切点相同，针按原顺序紧挨着插入。

#### 变异检验（常驻：`mutation_check_longctx_suite.py`，27 / 27）

判据同 P10 / P11（`fail > 0`、红段 ⊇ must、红段 ⊆ may）。段是 `const` / `header` / `hash` / `haystack` /
`line_start` / `doc` / `final_answer`、`suite.{counts,needles,questions}`、`score.questions`、`score.<题型>`。27 条覆盖：

* 随机流：种子、名字长度、深度公式 / 舍入 / 洗牌、VT 链重排、干扰针编号、MQ 题面；
* `haystack`：点文件、site-packages 过滤、`errors="ignore"`、相对路径、绕回、截断量；
* `line_start`：「以 Ċ 结尾」与「就是 Ċ」、4096 上限；以及切点的稳定排序、BOS、哈希分隔符；
* `score`：Unicode `\w` / `\d` 退回 ASCII、丢掉 `(?<!\d)`、`exact`、`forbidden`；
* `final_answer`：`rfind` 改 `find`、去掉 `strip`、`lower()` 不展开 U+0130。

没有一条在 may 之外的段红过。

> **首跑 26 / 27**。`lc_haystack_slice` 的 must 里写了 `doc`，实测不红。追查：变异后的正文 = 原正文 + 越界那个文件
> 多读的尾巴，而 `build_document` 只用 `body[:body_length]`，尾巴不可见，对文档是等价变异。声明按推理改正，理由写在
> 脚本里，不是照抄实测。同一轮还补了两处**用例**缺口：
> ① `line_start` 的长片段用例原来 depth=0.0001，`cut = 0`，根本走不到 4096 上限，改成 0.001（应停在 4101）；
> ② `exact` 只在 2H 上有「全中 + 多一个编号」的答案，补了 MK 的一条。

#### 本轮补库（`~/aether`，已重编；全部用 CPython 3.12 对拍）

| 补了什么 | 为什么 / 对拍 |
|---|---|
| `random.Random(seed)`（`rt/pyrandom.go` 的 MT19937 内核对应 `_randommodule.c`：`init_genrand` / `init_by_array` / 取绝对值后按 32 位切种子 / `genrand_res53` / `getrandbits`；`assets/lib/random.ae` 的 `Random` 类逐行对应 `Lib/random.py`：`randrange`（三种报错原文）/ `randint` / `choice` / `shuffle` / `sample`（含 setsize 两条路径）/ `uniform` / `seed`） | 题集的全部随机内容由它决定。golden `34_pyrandom`：10 个种子（含负数、2³²−1、2³²、2⁴⁰+5、±2⁶³）× 全部方法 + 9 条报错 + 2000 次取数跨多次 refill，201 行与 CPython 逐字节相同。模块级 `random.seed` / `random.random` 等仍是 Go 的 PCG（没改）。限制：种子与 `getrandbits` 是 64 位（k ≤ 63）；str/bytes 种子、`sample(counts=)` 未实现 |
| `glob` 模块（`glob.glob(pathname, recursive, include_hidden)` / `escape` / `has_magic`，`rt/pyglob.go` 逐个对应 `Lib/glob.py` 的 `_iglob` / `_glob0` / `_glob1` / `_glob2` / `_rlistdir` / `_iterdir`）与 `fnmatch` 模块（`fnmatchcase` / `fnmatch` / `filter`）；`os.symlink` | `fnmatch` 不经过正则引擎：直接按 `fnmatch._translate` 定义的记号匹配（`[!…]`、首位 `]`、空区间删除、末尾 `-`、`[a-c-e]` 的字面 `-`……），因此不受 Go RE2 与 Python `re` 语法差别影响。golden `35_glob`：28 个模式（`**` 跟随目录符号链接、断链、点文件、`include_hidden`、名为 `x.py` 的目录、`escape`、空模式）+ 32 条 fnmatch，61 行相同。唯一差别是结果顺序：这里每层按名字排序，Python 按 `scandir` 的目录顺序（未定义）；调用方本来就要 `sorted()` |
| `os.read_text(path, encoding, errors="strict"\|"ignore"\|"replace")` | 每段非法序列的区间与 strict 报错时相同，`ignore` 跳过、`replace` 换一个 U+FFFD；未知处理器名只在真遇到解码错误时才抛 `LookupError`（同 CPython 的惰性查找）。golden `36_read_text_errors` 150 行相同 |
| `str` / `char` 的 `isalpha` / `isdecimal`（新增）/ `isdigit` / `isnumeric` / `isalnum` / `isspace`；`str.lower()`、`char.lower()`；`strip` / `lstrip` / `rstrip`（无参数）、`split()` / `rsplit()`（无分隔符）的「空白」——**改成与 CPython 3.12 逐码位一致**（`rt/pyunicode.go` + 生成的 `rt/pyunicode_tables.go`，生成器 `tools/gen_pyunicode.py`） | 原来全是 Go 的 `unicode` 包：版本是 Unicode 17（CPython 3.12 是 15.0），定义也不同。全码位比对：`isalnum` 少认 1151 个（`²³¹¼½¾`……）、多认 9658 个；`isspace` 漏 `\x1c`–`\x1f`；`isdigit` 漏 128 个非十进制数字；`lower()` 有 56 处不同，外加希腊文末尾 sigma 规则。生成器从 CPython 自己的方法逐码位读表：末尾 sigma 要的 cased / case-ignorable 两个属性 Python 不直接暴露，用 `("X"+"Σ").lower()` 与 `("AX"+"Σ").lower()` 两次探测读出来。golden `33_pyunicode`：六个判定与 `lower()` 的全码位 sha256、末尾 sigma / U+0130 / `\x1c` 样例、`split` / `rsplit` 各种 maxsplit，107 行相同 |
| 顺带修的缺陷：`rsplit(None, n)` | 剩余的左段原来被 `TrimSpace` 两头去空白（Python 只去尾部：`"  a b c".rsplit(None, 1) == ['  a b', 'c']`），字段数 ≤ n+1 时的提前返回也会丢掉开头空白。现在按 CPython `stringlib` 的 `split_whitespace` / `rsplit_whitespace` 逐步实现（字节下标，非法 UTF-8 原样保留） |

**全量回归（Linux，`./run_tests.sh` 无参数、无环境变量，实测 2026-11-27）：脚本 25 个，`pass=21820 fail=0`，
退出码 0**（P11 的 21442 + 本轮 378）。标准库语义改动之后，其余 24 个脚本的逐脚本数字一条未动、全绿。用到被改方法的
模块都在其中：`formats`（`lower` ×6）、`gguf_split`（`isdigit` ×3）、`model_spec` / `model_probe`（`lower`）、
`environ`（`strip` / `split`）。Aether 自己的 `go test ./...`：`compiler` ok（445 s，含本轮四个新 golden 用例；`TestRun/3[0-6]_` 七个全过）、`rttensor` ok、`go vet ./assets/rt/` 无输出；唯一的红仍是 P9 已记录的 `cmd/aether TestURIPath`。

#### 留给后续的（本轮发现、未动）

* `upper()` / `casefold()` / `title()` / `capitalize()` / `swapcase()` / `isupper()` / `islower()` 仍是 Go 语义（例如
  Python 的 `"ß".upper()` 是 `"SS"`）；`splitlines()` 的边界集合、`int()` / `float()` 去空白的规则也没对齐。
* `os.path.relpath` 是 Go 的词法 `filepath.Rel`；Python 先 `abspath` 再算。路径同根时两者一致（本模块就是这种情况），
  相对根与绝对路径混用时不同。
* 判定表对应 CPython 3.12（Unicode 15.0）；换 3.13（15.1）/ 3.14（16.0）当基准要重跑生成器。
* 这次改了 prelude 里已有方法的语义，`~/aether` 下用 Aether 写的其它程序（例如 A2 上的 `qwenjev`）**下次用新编译器
  重编时**，对非 ASCII 字符的 `isalnum` / `isspace` / `strip` / `split` 结果可能变（变得与 Python 一致）。已编好的二进制不受影响。

复现（Linux，输出即本节数字）：

```bash
cd ~/DeepInfer-ECS/aether
python3 -I oracle_longctx_suite.py                     # 重生成基准（幂等，189781 B，sha256 5137fb60da8d85b6…）
aether run test_longctx_suite.ae | tail -1             # ---- pass=378 fail=0
python3 -I mutation_check_longctx_suite.py             # 27/27，退出码 0
./run_tests.sh                                         # 25 脚本 / pass=21820 fail=0
cd ~/aether && python3 tools/gen_pyunicode.py | gofmt | cmp - assets/rt/pyunicode_tables.go   # 表与 CPython 3.12 相符
go test ./compiler/ -run 'TestRun/3[3-6]_' -v          # 四个新 golden 用例
```


### 第十四轮（P13）：cli/models（选模型：本地 GGUF 或 Hugging Face 预设）

§10 剩下的两个候选里，`deepinfer/logger.py` 不可等价：它的语义长在 Python `logging` 的 handler / formatter 层级与
`multiprocessing` 的进程类上，Aether 两样都没有对应物。所以选 `deepinfer/cli/models.py`（214 行，8057 B）。它一半是
确定性逻辑：预设、`repo:QUANT` 解析、GGUF 挑选、缓存查找、meta 目录查找、训练长度推断、`resolve` 的分支；另一半是网络
（`urllib` 探测 huggingface.co、`huggingface_hub` 下载）。

**网络这一半照「离线」复刻，而不是跳过**。没有网时原版每一步都是确定的：
探测失败 → 打印换镜像提示并写 `HF_ENDPOINT` → 下载抛错 → 包成 `DownloadError("could not download … from <镜像>: <首行>")`
→ `resolve` 退回磁盘上已有的 meta 目录并打印 `offline: …`。这正是测试能钉住的全部网络行为。Aether 版把网络做成注入的
`Transport` 接口，缺省 `OfflineTransport` 就是这条路径；oracle 那边把 `urlopen` 和 `huggingface_hub` 的三个函数换成
抛同一条消息的桩。真正联网的实现（HF API、下载）没有写，属于 I/O，不在可对拍范围内。

| 模块 | Aether 实现 | Python 基准 | 断言 |
|---|---|---|---|
| 模型选择（`PRESETS` / `cache_dir` / `preset_for` / `parse_hf` / `_matching` / `pick_gguf` / `use_mirror_if_needed` / `download_gguf` / `download_meta` / `find_meta` / `trained_length` / `resolve`） | `aether/cli/models.ae` | `deepinfer/cli/models.py` | **478 / 478** |

> 基准：`oracle_cli_models.py` exec 原版（桩只有离线传输）。158 个用例都是数据：`kind` + `args` + 环境（HOME /
> DEEPINFER_CACHE / HF_ENDPOINT，空串代表未设——原版的每次读取都是 `os.environ.get(...)` 再看真假）。每个用例比三面：
> 返回值或异常（`SystemExit` 是可观测行为）、打印的行、跑完后的 `HF_ENDPOINT`。原版 sha256 前缀 `e0169c41…`，一个字节未改；
> 基准 67105 B，sha256 `a6dce517f1c2ffac…`，重跑幂等（首版把临时目录名的后 8 位写进了用例名，两次生成 sha 不同，已改成固定标签）。

原版行为、照样复刻（都钉在用例里）：

* **缺省缓存根下的 GGUF 永远命中不了**：`download_gguf` 用 `".cache" not in path.parts` 跳过 HF 自己的缓存子目录，
  但查的是**整条路径**。`~/.cache/deepinfer` 本身就含 `.cache`，于是每次都去下载（离线时直接报错）。
  `DEEPINFER_CACHE` 指到不含 `.cache` 的目录才会命中。看上去是原版缺陷。
* `Path.rglob("*.gguf")`（3.12）：带出点文件、进点目录、也带出**名为 `*.gguf` 的目录**，不进符号链接目录。
  Aether 版按 `Path.walk` 的先序复刻，只是目录内按名字排序，Python 按 scandir 顺序。
* `SystemExit` 不是 `Exception`：`pick_gguf` 在 `with _downloading` 里抛出的 `SystemExit` 不会被包成 `DownloadError`。
  Aether 版的下载包装只接 `TransportError`，同样放它过去。
* `HOME=""` 时 `Path.home()` 是 `/`；`trained_length` 的 `x or y or 4096` 链（0 / False / {} 都落到下一个）、
  `rope_scaling` 是非 dict 真值时的 `AttributeError` 文案、`int("12k")` 的 `ValueError` 文案都照原文。

#### 本轮补的与修的

| 改动 | 为什么 |
|---|---|
| `~/aether`：`os.path.islink`（`rt.IsLink`，`Lstat` 判链接，断链也算） | `rglob` 不进符号链接目录，要能区分 |
| `aether/pypath.ae`：新增 `stem`；**修两处 P11 的缺陷**：`join("/", x)` 原来是 `"//x"`（`"/" + "/" + x` 被当成「开头恰好两个 /」保留下来），`join(a, "/abs")` 原来没让绝对路径取代 base，`join("", x)` 原来是 `"/x"`；`name(".")` 原来是 `"."`（Python 是 `""`） | 由 `cli_models` 的 `HOME="/"` 用例暴露。P11 的用例只有 `normalize` / `suffix`，没测 `join` / `name` / `parent`。这次把 14 条 `join` 与 14 条 `name` / `parent` / `stem` 的 CPython 基准加进 `oracle_model_probe.py`，`test_model_probe` 2022 → **2078** |

#### 变异检验（常驻：`mutation_check_cli_models.py` 26 / 26；`mutation_check_model_probe.py` 28 → 30）

`cli_models` 的段取 `<函数组>.<方面>`，方面是 `result` / `printed` / `hf_endpoint`。「打印了什么」「HF_ENDPOINT 有没有
被写」是独立的可观测面，有的变异只动其中一面（例如不写 HF_ENDPOINT、不打印下载提示）。26 条里有 3 条把原版的怪行为
「修好」：缓存过滤只看相对路径、`rglob` 跟随符号链接、只看 `config.json` 就算 meta 齐全。它们必须红，因为本轮复刻的是
原版，不是更合理的版本。`model_probe` 那边加了 2 条，把本轮对 `pypath` 的两处修正放回去（`join` 一律补 /、
`name(".")` 给 `.`）；原有 3 条 `pypath` 变异的 must / may 按新的 `join` / `parts` 段重推。

> **首跑 24 / 26，两条判 FAIL，各是一类问题**：
> ① `cm_cache_filter_relative` 的 must 里写了 `resolve.hf_endpoint`，推导漏了一步：变异后 GGUF 命中了，改在下载 meta
> 时换镜像，两边跑完 `HF_ENDPOINT` 都是镜像。声明按推理改正，理由写在脚本里。
> ② `cm_rglob_follow_links` 一条都没红。原因是**夹具错了**：符号链接的相对目标少写一级，`../../real-target` 从
> `cache/models/org--linked/` 解析出去是 `{ROOT}/cache/real-target`，不存在。链接是断的，「不进符号链接目录」根本没测到。
> 改成三级、重生成基准后，该变异红 3 条。这是变异检验抓出**测试本身**缺口的又一例。

**全量回归（Linux，`./run_tests.sh` 无参数、无环境变量，实测 2026-11-27）：脚本 26 个，`pass=22354 fail=0`，
退出码 0**（P12 的 21820 + `test_cli_models` 478 + `test_model_probe` 新增的 56 条 `pypath` 断言；`pypath` 的两处修正之后，
用到它的 `model_probe` / `hugging_face.config` / `longctx_suite` 照旧全绿）。Aether 的 `go test ./...`：`compiler` ok（476 s）、
`go vet ./assets/rt/` 无输出，唯一的红仍是 P9 已记录的 `cmd/aether TestURIPath`。

#### 留给后续的（本轮发现、未动）

* 真联网的 `Transport`（`list_repo_files` / `hf_hub_download` / `snapshot_download` / 探测）没写。
* `Path.expanduser` 只支持 `~` 与 `~/…`；`~user`（查 pwd）与 HOME 未设时的 pwd 回退没有实现。
* `config.json` 不是合法 JSON 时，两边的异常类型与文案不同（`JSONDecodeError` vs `JSONError`），没有用例。

复现（Linux，输出即本节数字）：

```bash
cd ~/DeepInfer-ECS/aether
python3 -I oracle_cli_models.py                        # 重生成基准（幂等，67105 B，sha256 a6dce517f1c2ffac…）
aether run test_cli_models.ae | tail -1                # ---- pass=478 fail=0
python3 -I mutation_check_cli_models.py                # 26/26，退出码 0
python3 -I mutation_check_model_probe.py               # 30/30，退出码 0
./run_tests.sh                                         # 26 脚本 / pass=22354 fail=0
```


### 验证方式

> **P6 起环境已变**：`torch 2.15.0` + `pytest 9.2.0` 已装入
> `C:/Users/13567/.workbuddy/binaries/python/envs/default`，`tests/` 整树可跑。
> 当前基线（P8 收尾实测）：`4 failed, 332 passed, 94 skipped, 1 warning, 6 errors`
> ——失败项自 P6 起**一个未增、一个未减**，均为环境问题，见 `HANDOFF_P7.md` §8。
> `324 − 299 = 25` 正是 P7 的新增用例数；`332 − 324 = 8` 正是 P8 的新增用例数
> （失败 / 错误 / 跳过三个数在 P7、P8 之间**完全不变**，故可判定为纯增量）。
> 下面这段「没有 torch / pytest」是 **P0 时期的历史前提**，保留以解释为何当初改走
> oracle 路线；本机仍**无 g++/clang++**，故 `tests/ecs/test_ecs_chunk_planner.py` 的 5 个
> `[False]` 参数化用例至今仍是 ERROR。

P0 时期本机 Python 3.13.12 **没有 torch / pytest**，无 g++/clang++，因此无法直接跑
原仓库的 pytest（`tests/ecs/test_ecs.py` 依赖 torch 才能 import 整条链路）。
采用的替代验证路径：

1. **Python 策略层 oracle**（`aether/ecs/oracle_transport.py`）：只用标准库，
   内联复刻 `ECSController.touch/heat/choose_device` 与 `ExpertKey.stable_id`
   （blake2b, digest_size=8, little-endian），跑 5 个场景并可用
   `--json expected_transport.json` 导出 packet 的十六进制。
2. **Aether 对照脚本**：把上一步的期望值写成断言，逐字段、逐字节比对。

### 已达成「逐字节一致」的部分

`transport.ae` 的二进制协议与 Python `struct.pack` 输出完全一致：

- 28 字节头：`struct.pack("<iiiqq", src, dst, layer, expert_id, count)`
- token blob：`struct.pack("<{count}q", token_ids)`
- 末尾 payload 原样拼接

覆盖的 5 组 packet hex（路由包 ×2、热复制切片 ×3、降级包、空 token 包、
含负值与 2^62 大值的包）全部与 Python 输出相同，且 `decode` 往返能还原
token_ids / payload / expert_bytes。

### environ：描述符协议无法移植，改对齐可观察语义

`environ.py` 是整个 P1 里唯一「实现结构无法照搬」的模块。Python 版的核心是
一个**非数据描述符**：

```python
class EnvVar(Generic[T]):
    __slots__ = ("init", "lock", "name")

    def __set_name__(self, owner, name):
        self.name = name           # 登记
        _descriptors[name] = self

    def __get__(self, instance, owner):
        with self.lock:
            if not isinstance(owner.__dict__.get(self.name), EnvVar):
                value = self.init(os.getenv(self.name))
                setattr(owner, self.name, value)   # 覆盖类属性 = 缓存
            return owner.__dict__[self.name]
```

`__set_name__` / `__get__` / 用 `setattr` 覆盖类属性做缓存，这三件事 Aether 一件
都没有（无描述符、无装饰器）。所以**不对齐实现结构，只对齐可观察语义**：

| 可观察语义 | Python 靠什么 | Aether 靠什么 |
|---|---|---|
| 同一输入 → 同一结果 | `init(os.getenv(name))` | 同 |
| 解析后不再看环境变量 | `setattr(owner, name, value)` 覆盖类属性 | `Registry._cache` |
| `rearm` 后重新解析 | `delattr` 式重置 | `_cache.discard(name)` |
| 跨条目依赖在读取时求值、`or` 短路 | `init` 里回头读 `envs.X` | `Registry` 传给 `_init`，语义相同 |

对应写法：

```
Python                          Aether
envs.DEEPINFER_NCCL_NUM_SMS     envs.int_value("DEEPINFER_NCCL_NUM_SMS")
EnvVar.__set_name__             Registry.register(name, entry) 里调 entry.bind
owner.__dict__ 覆盖式缓存        Registry._cache
@EnvVar 装饰器                   普通函数 + 显式 EnvVar(v => fn(v, reg))
```

「短路」这件看不见的事被 `is_resolved` 变成了可断言事实：`cross_dep` 里
`engram_falsy_with_nvidia` 断言 `accelerator_resolved=true`（raw 为假才去读
`ACCELERATOR`），`accelerator_resolved_when_truthy=false`（raw 为真就没读）。

`_py_repr` / `_py_repr_tuple` 逐字节复刻了 Python 的 `repr` 引号规则（优先单引号；
含 `'` 且不含 `"` 时改用双引号）与单元素元组的尾逗号 `('a',)`，因为
`choice(...)` 的错误文案是本模块自己写的，可以比全串。而 `int()` / `float()` 的
尾段是内建函数文案、两语言必然不同，基准里用 `exact_message=false` 标记，只比
类型 + `"DEEPINFER_XXX: "` 前缀。

### olmoe_spec：用结构化接口切断「传递性阻塞」

`olmoe_spec.py` 顶上有一行 `from deepinfer.moe.gguf_index import GGUFIndex`，而
`gguf_index.py` 需要 `numpy` + `gguf`（本机都没有）。但这行依赖是**名义上的**：
`spec_from_gguf` 从 index 身上只取两样东西。

```python
metadata = index.metadata            # dict[str, object]
names = set(index.tensor_names())    # list[str]
```

所以移植时不去碰 numpy 反量化，而是把「spec 眼里的 GGUFIndex」定义成一个结构化
接口，任何实现了这两个成员的对象都能喂进去：

```
interface GGUFIndexLike:
    prop metadata -> dict[str, any]
    def tensor_names() -> list[str]
```

两点说明：

- Python 的 `tensor_names(prefix="")` 带可选前缀，而本模块只以无参形式调用。
  Aether 的接口匹配要求签名**完全一致**，所以这里把签名收紧成 `tensor_names()`，
  实现方也就不必再关心前缀语义。
- 测试里的 `FakeIndex` 就是「一个 dict + 一个字符串列表」，455 条断言全部由此
  驱动——没有一行张量读取。这证明**接口边界划对了**：张量反量化属于
  `gguf_index.py`，与 spec 的结构校验完全正交。

同理，`expert_worker_pool.py` 只用到 `PendingRemoteChunk` 的鸭子类型，
`gguf_split.py` 只用到 `GGUFIndex` 的 `metadata` / `tensors` / `tensor_names`。
这三个模块的阻塞都可以用同一手法解开。

至于 `gguf_index.py` 本身，当时判断它「绕不过去」，理由是需要 gguf 库的数值行为。
**这个判断后来被推翻了**：`moe/gguf_table.ae` 把 24 种 GGML 量化格式的反量化逐位
复刻了出来（26 格式 × 4 seed = 104 组与 gguf-py 逐位一致），剩下的表头解析纯标准库
即可。详见 `aether/HANDOFF_P3.md`。

### model_spec：`torch` 只有名字，没有数值

`model_spec.py` 顶上有 `import torch`，看起来和上面三个一样棘手，实际比它们更
容易——因为 torch 在这个模块里**从不参与计算**，只当三个可比较、可 `str()` 的
标记用：

```python
_DTYPE_ALIASES = {
    "float16": torch.float16, "fp16": torch.float16, "half": torch.float16,
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    "float32": torch.float32, "fp32": torch.float32, "float": torch.float32,
}
```

`_dtype(...)` 只做「字符串 → 这三个对象之一」的查表；`ModelSpec.dtype` 只被
赋值、比较、`str()`；`json.dumps` 侧也仅取 `str(dtype)`（得到 `"torch.float16"`）。
所以移植时用一个只有 `name` 字段的 `_Dtype` 类（`str()` 给 `"torch."+name`）就
完全等价，**不需要任何张量库**。

这一点与原文件里的 `dataclass` 改造是两件事，但同属「只对齐可观察语义」：

| Python | Aether | 为什么 |
|---|---|---|
| `@dataclass(frozen=True, slots=True)` 33 字段 | 全字段声明 + `__init__` 18 位置 + 15 具名默认 | Aether 无数据类语法；具名实参可用，所以 15 个可选字段不必写 33 个位置实参 |
| 类属性覆盖 `family = "qwen2"` | `prop family -> str` 子类覆盖 | 子类重声明基类字段会报「字段 X 与基类 Y 的字段重名」 |
| `@property` | `prop` | 同名对应关系 |
| `("qwen2",)` 单元素元组 | `list[str]` | 语言不支持单元素/空元组；内容与顺序一致，仅错误消息里手工渲染成元组形态 |
| `**kwargs` | 按键名显式构造 | 无变长关键字参数 |
| `torch.dtype` 三态 | `_Dtype` 哨兵 | 见上 |

`to_dict()` 保留 33 字段（供测试整体比对），`to_gpt_config()` /
`to_model_config()` 返回 `AttrDict`——这与原版一致，也是 `build_model_config`
的返回类型，`hugging_face.qwen2_config` 直接透传。

---

## 二、为完成移植而补的 Aether 能力

按用户「没有的部分就添加」的指令，对 `E:\Aether` 做了以下改动
（改完必须重建 `aether.exe`，因为 `assets/**` 是 `//go:embed` 内嵌的）：

| 文件 | 改动 |
|---|---|
| `assets/rt/hash.go` | 补齐 `hashlib.blake2b`（`digest_size`、`key` 语义与 Python 一致） |
| `assets/rt/rtstruct/struct.go` | 新增 `HexOf`（字节 → 小写 hex，对齐 `bytes.hex()`） |
| `assets/rt/rtstruct/struct.go` | **修复缺陷**：格式字符 `'q'` 原先与 `'Q'` 共用无符号逻辑，负值被读成 18446744073709551615，现按 signed long long 解释 |
| `assets/rt/task.go` | `WaitGroup` 新增 `WaitTimeout(seconds float64) bool`（对应 `thread.join(timeout)`） |
| `assets/lib/prelude.ae` | 绑定 `WaitGroup.wait_for(seconds) -> bool` |
| `assets/lib/binpack.ae` | 暴露 `hex_of` |
| `assets/rt/str.go`、`compiler/gen_expr.go` | 新增 `ParseUint`（u64 字面量溢出问题） |
| `compiler/gen.go` | `knownPkgs` 注册 Go 包 `rtstruct` |
| `assets/lib/os/path.ae`、`assets/lib/sys.ae`、`assets/lib/latex.ae` | **P9 修缺陷**：标准库里全部 7 个公开模块级变量补上类型注解（`os.path.sep: str`、`sys.argv: list[str]`、`sys.stdin/stdout/stderr: File`、`sys.platform: str`、`latex.FN_LETTERS: str`）。编译器先检查**所有**类的 `__init__`、再检查各模块顶层代码，没注解的模块级变量在前一阶段还没有类型，于是任何类的 `__init__` 里一读 `os.path.sep` / `sys.argv` 就编译失败。Python 里在构造器读 `sys.stderr`、`os.sep` 是常态（`deepinfer/logger.py` 这类模块都会撞上） |
| `compiler/check_expr.go` | **P9 修缺陷**（报错文案）：上面那种情形跨模块时原来报「模块 os.path 中没有 'sep'」，误导人去查拼写；现在与本模块同类情形一致，报「模块 X 的全局变量 Y 的类型要在该模块顶层代码检查后才能确定，`__init__` 中暂时不能使用」并提示加类型注解。只改诊断，不改检查顺序 |
| `tests/run/29_init_module_vars.ae`（+`.out`）、`tests/errors/init_module_vars.ae`、`tests/errors/helpers/modvars.ae` | P9 回归用例：前者在 `__init__` 里读 `os.path.sep` / `sys.argv` / `sys.platform` / `sys.stdout`（**旧二进制编译失败**，新二进制输出与手写的 `.out` 逐字节相同）；后者钉住跨模块 / 本模块两种报错文案，并断言「有注解的可以用」「普通方法里可以用」两条不报错。辅助模块放子目录，免得被 `tests/errors/*.ae` 当成用例 |
| `assets/rt/file.go`、`assets/lib/os.ae` | **P11 补库**：`os.read_text(path, encoding="utf-8")`（`rt.ReadText`）——Python `Path.read_text` 的可观测语义：`utf-8` 保留 BOM、`utf-8-sig` 去掉；严格 UTF-8，`UnicodeDecodeError` 的出错区间 / 原因 / 文案逐分支对应 CPython `utf8_decode`；通用换行；编码名规范化，未知名抛 `LookupError`。原有 `os.read_file` 不动（它总去 BOM、不校验、不转换换行），移植层凡原版是 `read_text` 的一律改用新函数（model_probe / config / formats / model_spec 四处） |
| `assets/lib/prelude.ae` | **P11**：`LookupError(Exception)`、`UnicodeError(ValueError)`、`UnicodeDecodeError(UnicodeError)`，与 Python 同名同层级（`except ValueError` 接得住解码错误，与原版一致）；`str.isprintable()` / `char.isprintable()`；`str.pyrepr()`（Python `repr(str)`，内建 `repr()` / `{x!r}` 的 Aether 形态不变） |
| `assets/rt/printable.go`（新文件，106 行） | **P11**：`PyIsPrintable`（Go `unicode.IsPrint` 减去 90 段 / 10615 个 Unicode 15.1–17.0 新分配码位——本机 Go 的表是 17.0、CPython 3.12 是 15.0，差集由全码位比对生成，反方向为空）、`StrIsPrintable`（空串为真）、`CharIsPrintable`、`PyReprStr`（CPython 3.12 `unicode_repr` 逐字节） |
| `tests/run/30_read_text.ae`（+`.out` 52 行）、`31_isprintable.ae`（+`.out` 730 行）、`32_pyrepr.ae`（+`.out` 15 行） | P11 golden 用例，`.out` 全部由 CPython 3.12 对同一批输入生成：23 段字节 × 编码名（BOM / CRLF / 每一类非法 UTF-8 / 截断 / 编码名别名与未知名）；0..0x10FFFF（代理区除外）全部可打印区间；14 个 repr 边界样例 + 全码位 repr 拼接后的 sha256。`go test ./compiler/` 的 `TestRun` 收录 |
| `assets/rt/pyrandom.go`（新）、`assets/lib/random.ae` | **P12**：`random.Random(seed)`——MT19937 内核逐行对应 `_randommodule.c`，`randrange` / `randint` / `choice` / `shuffle` / `sample` / `uniform` / `seed` 逐行对应 `Lib/random.py`（报错原文照搬）。模块级 `random.*` 仍是 Go 的 PCG。golden `34_pyrandom` 201 行 |
| `assets/rt/pyglob.go`（新）、`assets/lib/glob.ae`（新）、`assets/lib/fnmatch.ae`（新）、`os.symlink` | **P12**：Python 3.12 的 `glob.glob(recursive, include_hidden)` / `escape` / `has_magic` 与 `fnmatch`（不经正则引擎，按 `_translate` 的记号语义直接匹配）。只有结果顺序与 CPython 不同（每层按名字排序）。golden `35_glob` 61 行 |
| `assets/rt/file.go`、`assets/lib/os.ae` | **P12**：`os.read_text` 加 `errors`（`strict` / `ignore` / `replace`；未知名惰性报 `LookupError`）。golden `36_read_text_errors` 150 行 |
| `assets/rt/pyunicode.go`（新）、`assets/rt/pyunicode_tables.go`（新，生成）、`tools/gen_pyunicode.py`（新）、`assets/rt/str.go`、`assets/lib/prelude.ae` | **P12 改语义**：`isalpha` / `isdecimal`（新）/ `isdigit` / `isnumeric` / `isalnum` / `isspace`（str 与 char）、`lower()`、无参 `strip` 一族与 `split()` / `rsplit()` 的空白，从 Go 的 `unicode`（Unicode 17、定义不同）改成与 CPython 3.12 逐码位一致；表由生成器从 CPython 自己的方法读出（末尾 sigma 的两个属性用 `lower()` 探测）。顺带修 `rsplit(None, n)` 吞掉左段开头空白的缺陷。golden `33_pyunicode` 107 行（全码位 sha256） |
| `assets/rt/pyglob.go`、`assets/lib/os/path.ae` | **P13**：`os.path.islink`（`Lstat` 判符号链接，断链也算）。`cli/models` 复刻 `Path.rglob` 时要区分「是目录」与「是指向目录的链接」 |

重建命令：

```bash
# Linux（P9，本机）
cd ~/aether
export PATH=$HOME/golang/bin:$PATH GOTOOLCHAIN=local CGO_ENABLED=0 GOCACHE=$HOME/.cache/go-build
go build -o bin/aether ./cmd/aether        # 2 核实测 5.4 s（Go 构建缓存已热）
./bin/aether version                       # Aether 0.3.0（P9 未改版本号）

# Windows（P1–P8 的原始写法）
cd E:/Aether
export GOCACHE=E:/Temp/13567/aether-dev/gocache GOTOOLCHAIN=local CGO_ENABLED=0
go build -o bin/aether.exe ./cmd/aether
```

### 移植中踩到的语言差异（供后续复用）

- `struct` 是关键字，不能作模块名 → 模块改用 `binpack`（Go 包名仍是 `rtstruct`）。
- `chan[T]` 没有 `len` → 队列深度用 `AtomicInt` 自己记账。
- `Mutex` 是 Go 的 `sync.Mutex`，**不可重入** → `submit` 里不能调持同一把锁的
  `choose_worker`，抽出 `_choose_locked()` 供内部调用。
- `select` 的 case 只接受 `ch.recv()` / `ch.send(v)` → 不能用「关闭通道」表达完成
  信号，改用 `AtomicInt` 0/1 + 1ms 轮询；Future 因此可以重复 `result()`。
- 接口**不做返回类型协变** → 实现类的 `make()` 返回类型必须写成接口类型本身，
  否则 `参数 factory：类型不匹配`。
- `any` 值用 `x as dict[str, any]` 收窄后可以下标访问；但 `dict` → `dict[str, int]`
  会抛 `TypeError`。
- `d.get(k)` 返回 `T?`；非空断言用 `x!`，默认值用 `??`。

### 第二轮（P1）新增的坑位

全部实测确认，证据脚本见 `aether/moe/_probe_lang.ae`（前一轮）、
`aether/_probe_env.ae`、`aether/_probe_env2.ae`（environ 轮）。

| 结论 | 影响 |
|---|---|
| `interface` 是**结构化**的（Go 式），签名齐全即自动实现，不需要 `implements` | 可直接用来复刻 Python 的 `Protocol` |
| `x as? SomeInterface` 就是 Aether 版的 `hasattr`；任意值（含从 `any` 取出的）都能判，`null` 即「没有」 | `memory_backend` 的 duck-typing 分支靠它实现 |
| `type_name(x)` 与 Python 的 `type(x).__name__` 一致（`int` / `dict` / 类名） | `describe()` 里 `type(x).__name__` 可逐字对齐 |
| `prop p -> any` **不等于**「任意类型的 p」：`bool` 字段、`int` 字段都不匹配 | 能力接口必须写精确类型 |
| **返回值类型也算签名**：契约写 `-> any`，实现窄成 `LocalPending` 就不再匹配（`as? ExpertTransport` 变 `null`） | `submit_chunk` 因此声明为 `-> any` |
| **`bool(any)` 不是 Python 的真值判断**：`any` 装的是 Go 接口值，**非 nil 即 true**，于是 `bool(装 false 的 any) == true` | 必须先 `as? bool` 窄化；已加 `truthy()` 帮手 |
| `json.dumps` 与 Python **逐字节一致**（含 `true/false`） | 字典比对统一用 `json.dumps` |
| 但 `str(dict)` 两边形态不同（Aether 输出 JSON 形态，Python 输出 repr 形态） | 不能用 `str(d)` 做基准 |
| `dict` 保持插入顺序；`setdefault` 键存在时不动位置、缺失时追加到末尾 | `metrics()` 的键序可逐字对齐 |
| 字面量 `int` 不能直接 `as? 接口`，要先落到 `any` 变量 | 探针/测试里的写法约束 |
| `import` 只能出现在**模块顶层**（函数体内 `import` 报错） | — |
| 空字典必须写明类型：`d: dict[str, any] = {}` | 否则「无法推断空字典的类型」 |
| 单引号是**字符**字面量，字符串必须用双引号 | — |
| 跨模块不能访问 `_` 私有成员 | `UnifiedMemoryTransport` 因此开了一个只读 `prop closed` 观察点；`Registry` 同理开了 `entry(name)` 供测试读条目定义 |
| **不支持装饰器**（`@EnvVar` 直接报错） | 一切 `@decorator` 都要展开成「普通函数 + 显式包装调用」 |
| **`in` 不支持元组**：`x in ("0", "", "false")` 报「请改用列表或集合」 | 改列表即可，语义相同；`_bool` 的四个假字符串是唯一受影响处 |
| **不支持 `%` 格式化**，只能 f-string | 探针与实现里约 10 处 `"%s: %s" % (...)` 全改 f-string |
| **`e.message` 可写**，改完 `str(e)` 同步、异常类型不变 | 这是 `raise type(e)(f"{name}: {e}")` 的唯一替代——Aether 没有 `type(e)`，就在原异常上就地加前缀再重抛 |
| `str(float)` 两边一致（`1800.0` / `1.2` / `0.0` / `nan` / `inf`） | 基准里的数值统一 `str()` 编码，绕开 JSON 浮点格式化差异 |
| `timedelta` 完整可用：`type_name` → `"timedelta"`、`as? timedelta`、`total_seconds()` | `GLOO_TIMEOUT` 等 4 个时长型条目可直接按类型断言 |
| `os.getenv(name) -> str?`，未设置返回 `null`（不是 `""`） | `str_or_none` / `int_or_none` 的「未设置」判断依赖这个区别 |
| `int("1_000")==1000`、`int(" 5 ")==5`、`int("+5")==5`，`int("0x10")` 抛 `ValueError` | 与 Python 一致，`_int` 不用自己写前后处理 |
| `dict` 缺键抛 `KeyError`，`k in d` 可用，`keys()` 保持插入顺序 | `rearm("不存在")` 的 `KeyError` 可直接对齐 |
| **`Mutex` 不可重入，所以不能只用一把锁**：`MAX_BACKTRACKING_TOKENS` 解析时会重入 `value("USE_NEXTN_DECODE")` | 保留 Python 的「每条目一把锁」+ 一把只保护 `_cache` 的锁，锁序固定「条目锁 → 缓存锁，永不反向」；解析期间不持缓存锁（否则 Go 并发写 map 是致命错误） |
| `null` 不能当「缓存未命中」的哨兵 | `_peek` 返回 `list[any]`（0 或 1 元素），把「没缓存」和「缓存住 null」分开——否则 `str_or_none` 未设置时每次都重新解析 |
| `x is list` / `x is dict` **必须给类型实参**：`is list` 报「需要 1 个类型实参，但给了 0 个」 | 写 `x as? list[any]` 判空，而不是 `is list` |
| **`as? list[any]` 匹配不上 `list[int]`**（泛型不协变，与 `dict → dict[str,int]` 抛 `TypeError` 是同一类问题的两个方向） | 把「任意列表」编码成字符串时必须 `as? list[int]` / `as? list[str]` / `as? list[any]` 分三支 |
| **接口匹配要求签名完全一致**：Python 的 `tensor_names(prefix="")` 不能靠默认值蒙过 `def tensor_names() -> list[str]` | 要么两边都带参数，要么两边都不带；本移植选了收紧成无参 |
| `sorted()` 是内建函数，元素须可比较（数字 / `str` / 实现 `Comparable`） | `sorted(names)` 可直接对齐 Python |
| `import` 的模块搜索根是**入口脚本所在目录**（不是被 import 文件所在目录，也不能多路径追加）。根目录入口可 `import engine.metrics` / `import moe.span_index` 等；但**入口脚本若放在子目录**里，就回不到根目录模块（会去找 `<子目录>\<名字>.ae`） | `pyrepr` 的 `repr(str)` 逻辑若被 `moe/` 依赖，只能另写一份局部副本；所有 `test_*.ae` 一律放 `aether/` 根或与被测模块同目录且只 import 同级/根可达模块 |
| **`AETHER_LIB` 只认单路径**：用 `;` 或 `:` 追加第二个目录都无效；相对导入 `import ..rootmod` 是语法错误（「模块名需要一个名字，但遇到了 '.'」） | 不要指望靠环境变量拼出多根目录 |
| **传递导入能回看到根**：根目录入口 → 子模块 → 子模块内部再 `import rootmod` 成功。只有「入口在子目录」时才断 | 需要跨模块协作时，让根目录测试脚本一路 import 下去即可 |
| 函数里改模块级变量必须显式 `global x`，否则报「不能在函数中直接修改全局变量」 | 计数器 `pass_count` / `fail_count` 每个函数都要声明 |
| **`sys.argv[0]` 是 Aether 版的 `__file__`**：`os.dirname(os.abspath(sys.argv[0]))` 无论 cwd 在哪、无论用相对还是绝对路径调用，都稳定落在脚本自身目录 | 读同目录基准 JSON 的测试统一用它定位；`os.abspath("模块名.ae")` 那种写法只在 cwd 恰好是该模块目录时才对 |
| `os.isabs` 不存在，要用 `os.path.isabs` | `os` 下有 `join` / `dirname` / `basename` / `extension` / `abspath`，但 `isabs` 只在 `os.path` 里 |
| `os.listdir(d)` 返回**裸文件名**，`os.glob(p)` 返回**完整路径**；`os.is_dir` / `os.is_file` / `os.exists` 齐全 | `gguf_split` 的分片发现可直接照搬 Python 语义 |

### 第三轮（`gguf_split` / `expert_worker_pool`）新增的坑位

证据脚本：`aether/moe/_probe_pool.ae` ~ `_probe_pool11.ae`（共 11 个，全部通过）。

| 结论 | 影响 |
|---|---|
| 接口里**可以**声明 `def wait() -> any`，方法名不必绕开成 `do_wait` | `PooledPending` 直接叫 `wait()`；早期绕名的版本导致 `as?` 永不命中、外壳被当成 pending 传下去 |
| **`as?` 是签名精确匹配**：`HasWait`（有 `wait()`）不匹配 `def do_wait()` 接口，反之亦然 | 想同时兼容两种写法要声明两个接口，各自判 |
| 可写 `prop` 必须在接口里声明 `set(v)` 段；**只读 prop 不匹配可写接口** | 给 `pending.owner = client` 打标用 `WritableOwner`，读用另一个 `ReadableOwner` |
| 字段值是 `null` → 匹配 `prop` 接口，**不匹配** `def` 方法接口（`HasMetrics` 判不上、`HasMetricsField` 判得上） | `metrics = None` 这种「有成员但不可调用」必须两级判，才能复现 Python 的 `hasattr` + `TypeError` |
| 只有方法的类 → 匹配 `def` 接口，**不匹配** `prop` 接口 | 同上 |
| **同一个类里字段与方法不能同名**（`成员 'xxx' 重复定义`） | Python 的「类属性 `metrics = None` + 实例方法 `metrics()`」无法用「字段 + 方法」直接对应，只能拆成两种接口 |
| **模块外访问不到 `_` 私有成员**（`_in_flight` / `_lock` / `_assigned` 都不行） | 测试侧只能从 `metrics()` 和 client 侧观察；`_in_flight` 的规则在测试里**独立重写一份**，反而形成两条实现路径的交叉验证 |
| **类继承改不了字段类型**（`StrInFlightClient(FakeClient)` 想把 `in_flight: int` 变 `str` 做不到） | 假 client 的 8 个变体全部独立声明，各带自己的字段集 |
| `list[any]` 不可为空：`-> list[any]` 的函数**不能** `return null` | 「返回 null 表示失败」要改成「抛异常由调用方接」 |
| `as? list[any]` **匹配不上** `list[dict[str, any]]`（泛型不变，与 `dict` 那条同源） | 编码器要先逐元素搬成 `list[any]`，否则静默落到 `str()` 分支 |
| `str(dict)` 给字符串值加双引号、给 `int` 不加；且分隔符是 `", "` / `": "` | 结构化字段一律**逐键比**，不要拼文本比 |
| `type_name(null)` 给 `"null"`，Python 的 `type(None).__name__` 给 `"NoneType"` | 要复现 `'NoneType' object is not callable` 必须显式写死 `"NoneType"` |
| `Mutex` 不可重入 → 锁只能包住「决策 + 记账」，实际 I/O 放到锁外 | `submit_chunk` 里 `_pick_locked()` 持锁选路，`client.submit_chunk` 在锁外执行 |

### 第四轮（P2：`model_spec` / `qwen2_config`）新增的坑位

证据脚本：`aether/_archive/probes-dev/_probe_p21.ae` ~ `_probe_p29.ae`（parse 全量比对 + 语义探针；已随本节收尾归档）。

**语法层：**

| 结论 | 影响 |
|---|---|
| 变量声明**没有** `let` / `var` / `local`，直接 `x = ...` | 从别的语言习惯过来的第一处报错 |
| 注释是 `#`，不是 `//` | 同上 |
| `try:` / `except X as e:` 是**冒号 + 缩进**（不是花括号）；`except ValueError:`（无 `as`）也合法 | `_py_int` 的 catch 后重抛就是靠这个 |
| **具名实参可用**：`S("y", b=5)` / `S(a="z", c=true)` 全通过 | 33 字段 `ModelSpec` 的 15 个可选字段全靠它，否则要写 33 个位置实参 |
| `import a.b` 只绑定**最后一段**名（`import core.attrdict` → 用 `attrdict.AttrDict`） | 写 `core.attrdict.AttrDict` 报「语句后面出现了多余的 '.'」 |
| **`_` 前缀是真正的模块私有**，跨模块完全不达 | `model_spec._dtype` / `._Dtype` / `._py_repr` 全部取不到 → 只能加公开薄包装（`dtype_for_test` / `py_repr` 等） |
| 顶层语句在 `import` 时**也会执行** | `model_spec.ae` 末尾原本自动调 `run_it()`，导致每次 import 都多打 6 行；改成独立 `_smoke_model_spec.ae` |
| 模块搜索路径 = **被 import 文件所在目录 → 主文件所在目录** → 标准库（`compiler/driver.go:133`） | `hugging_face/qwen2_config.ae` 里的 `import model_spec` 只有**入口脚本放根目录**才解得开；把 `test_qwen2_config.ae` 放子包目录试过，两条 import 全失败 |
| **不支持单元素元组** `("qwen2",)` 与空元组 `()` | `model_types` / `architectures` 只能 `list[str]`，错误消息里手工渲染成元组形态 |
| 2 元素元组可用且 `as? (int, int)` 能窄化；`as? list[any]` / `as? (any, any)` 都**不**匹配 | `window_size` 逐用例拆开；泛型协变缺席的又一处 |
| 空 dict / 空 list **必须带类型注解**（`d: dict[str, any] = {}` / `xs: list[str] = []`） | 「无法推断空字典的类型」 |

**语义层（这几条是 P2 花时间最多的地方）：**

| 结论 | 影响 |
|---|---|
| **`any` 的 `if` 恒为真**：`x: any = false; if x:` 走的是 true 分支 | 基准 JSON 里 `want["ok"]` 是 `any`，56 条错误用例全被判成「应该 ok」；读 bool 字段必须 `x as? bool` + 判 `null`（封装成 `truthy_flag()`） |
| Aether 的内建真值判断**只接受 bool**：`if 0` / `if null` / `(null or 5)` 全是编译错误 | 必须移植 `_truthy()` 复刻 Python 真值 |
| **`AttrDict` 不是 dict 子类**（持有 `data: dict[str, any]` 的普通类）→ `as dict[str, any]` 抛 `TypeError: 无法把 AttrDict 转换为 dict[str, any]` | 先 `as attrdict.AttrDict` 再取 `.data`；顺序若反过来，`enc` 会落到 `str()` 分支得到 `AttrDict(data={...})` |
| **`json.loads_dict(text)` 的返回值已被窄化**，再 `as dict[str, any]` 会触发**编译器内部** Go 编译错误 | 直接用，不要多此一举地转换 |
| **可空类类型不能再 `as`**：`spec: ModelSpec? = null; spec = ...; spec as ModelSpec` → 编译器 bug（生成的 Go 报 `cannot convert *ModelSpec to ModelSpec`） | 容器一律声明成 `any`，只在最后 `as` 一次 |
| `str` 与 `any` 不能直接相加：`"x" + we["kind"]` → 「不能把 str 和 any 相加」 | 一律 `str(...)` 包一层 |

**Python 语义复刻的三个手工点**（Aether 内建行为与 CPython 不同，必须 catch 后重抛）：

| 场景 | Aether 内建 | CPython | 处理 |
|---|---|---|---|
| `4 % 0` | `ZeroDivisionError: 整数对零取模` | `integer modulo by zero` | `kv_heads <= 0` 时手工 `raise ZeroDivisionError("integer modulo by zero")` |
| `int("abc")` | `ValueError: 无效的整数："abc"` | `invalid literal for int() with base 10: 'abc'` | `_py_int` 里 catch 后按 Python 原文重抛 |
| `d["missing"]` | `KeyError: "hidden_size"`（双引号） | `['hidden_size']`（`str(e)` 是 `repr(key)`） | 缺键一律 `raise KeyError("'x'")` |

**`list[str]` 的 repr 陷阱**（这条不查会静默错，最难发现）：

`_py_repr_container` 最初只写了 `as? list[any]` 一个分支，而 `list[str]` **不**
匹配 `list[any]`（泛型不变），于是一路落到末尾 `str(value)`，得到 Aether 的 JSON
形态 `["gemma2:gemma2", "qwen2:qwen2"]`（双引号），而 Python 的 list repr 是
`['gemma2:gemma2', 'qwen2:qwen2']`（单引号）。`get_adapter` 的「supported: ...」
后半句因此 6 条用例全错，**但整串看起来几乎一样**。

修法是按元素类型逐个窄化（`list[str]` → `list[int]` → `list[float]` →
`list[bool]` → `list[any]`），每个分支各自用 `_py_repr_str` / `str` / `True|False`。
这与「`as? list[any]` 匹配不上 `list[dict]`」是同一条语言限制的第 N 次出现——
**凡是 `as? list[any]`，都要怀疑它是否真的匹配到了。**

### `expert_worker_pool` 的一处有意分叉（已显式测试）

`PooledPending` 的存在导致行为分叉，这是**有意的**，不是没对齐：

| 场景 | Python 原版 | Aether 版 |
|---|---|---|
| pending 有 owner 字段（`PendingRemoteChunk`） | 打标成功、`owner.wait_chunk(pending)` | 完全相同 |
| pending 是 `slots` 式、无 owner 字段 | `pending.owner = client` 抛 `AttributeError` 被 `except: pass` 吞掉 → 提交得进去、`wait` 报 `has no owning worker`，worker 的 `wait_chunk` **一次都没被调用**（`requests=0`） | 包一层 `PooledPending`，owner 记在壳上、`wait` 转发内层 → 能正常等回来，`requests=1` |

实现上区分「壳 vs 原生 pending」的判据是**有没有 `inner` 字段**（`HasInner`），
而**不是**「有没有 `wait()`」——真实 `PendingRemoteChunk` 自带无参 `wait()`，
按 `wait()` 分派会把原版那条 `owner.wait_chunk` 路径截断，导致 `requests` /
`bytes_*` 不再累加。`test_expert_worker_pool.ae` 里的 `test_sealed_pending()`
先把基准记录的原版行为逐条钉死，再断言移植侧语义，确保分叉是「已知且稳定」。

### 第五轮（P4：`engine_type` / `span_index`）新增的坑位

证据脚本：`engine/_probe_enum*.ae`、`engine/_probe_float.ae`、`moe/_probe_slice.ae`（均临时探针，已清理）。

| 结论 | 影响 |
|---|---|
| **Aether 没有 enum 语法、也没有 `static let`**（类体内写 `static let NORMAL: int = 0` 报「类型声明中只能包含字段、方法和属性」） | 枚举只能用「普通类 + 模块级 `const` 实例」；`static def` 可用，`static let` 不可用 |
| **类默认 `==` 是引用相等**（`EngineType("NORMAL",0) == NORMAL` 为 false）；必须显式写 `__eq__` 才有值相等 | 有值的语义类（枚举、dataclass 替身）都要补 `__eq__`，否则跨实例比较出错 |
| **Aether 静态类型直接拒绝 `EngineType == int`**（编译期「不能比较 EngineType 和 int」），比 Python 更严格 | Python 里 `e == 0` 返回 False 这条无法在 Aether 写出返回值，只能在注释里声明该差异 |
| **`as?` 用在非可空的值类型上会触发编译器 bug**（`NORMAL as? EngineType` 生成非法 Go：`cannot convert *EngineType to EngineType`） | 判「是不是某值类型」不要用 `as?`；对象类型才用 `as?` |
| **`hash()` 不存在**（「Aether 不提供 hash()；字典和集合会自动处理哈希」） | 不能断言 `hash(a)==hash(b)`；改用 `a == b` + 同一性（`by_value` 返回 `const`）来等价验证 |
| **私有成员（`_foo`）跨模块不可见**：`idx._lengths` 报「'_lengths' 是私有成员，只能在模块 span_index 中访问」（Python 只是弱私有） | 测试要读内部状态时，实现侧补只读接缝 `length_for_test` / `postings_for_test`（沿用 `model_spec` 的 `*_for_test` 约定） |
| **`.get()` 取出的 `set` 后再改，必须先判空再调 `.add()`**（「值可能为 null，不能直接调用 .add()」） | `bucket = d.get(k); if bucket == null { 新建并写回 } else { bucket.add(x) }`，不能靠「写完再看」 |
| `sorted` 的 tuple key 可用：`key=s => (0.0 - s[0], s[1])` 精确复刻 Python `key=lambda it: (-it[0], it[1])`（负浮点 + int 混合比较，同分按 id 升序） | `search` 的排序可 1:1 照搬 |
| `list` 切片 `xs[a:b]` 可用；`set` 可迭代、`len(set)` 可用（无 `set.len()`）；定长元组 `(int, float)` 可作返回类型与 `list` 元素 | `add_document` 的 `token_ids[start:stop]`、`search` 返回 `list[(int, float)]` 均可直接写 |
| **浮点 `str()` 两边逐字一致**（`1/3`、`2/3`、`1/7`、`5/4`、`128/3`、`1/128` 等 8 个样本全同） | `score` 直接用 `str(score)` 编码比对即可，无需 `struct.pack` 位模式 |
| 顶层 `run_all()` **不会自动执行**（与「顶层 `main()` 会被自动调用」是不同机制）；探针脚本必须末尾显式写 `run_all()` | 所有新测试脚本结尾都显式调用 `run_all()` |
| **变异测试脚本必须用二进制读写**：Python 文本模式写回会把 LF 转成 CRLF，污染源文件换行（本仓库统一 LF） | 恢复源文件一律 `read_bytes` / `write_bytes`，并在结束时校验 sha256 |

> **⚠ 更正（P5 实测推翻）**：上表第一条「**Aether 没有 enum 语法**」是**错的**。P5 实测
> `ecs/controller.ae:26` 早已在用 `enum Tier:`，语义为：`Domain.GENERAL == Domain.GENERAL`
> → `true`、`== Domain.CODE` → `false`、`int(d)` → 1、`str(d)` → `Domain.GENERAL`、可放进
> `list` 迭代。P5 的 `draft_policy.ae` 直接用原生 `enum Domain:` / `enum Tier:` 落地。上表该行
> 关于「只能用普通类 + 模块级 const」的推论作废（`static let` 不可用那条仍成立）。

### 第六轮（P5：`draft_policy`）新增的坑位

证据脚本：`spec/_probe_p5*.ae`、`specdecode/_smoke_dp{,2}.ae`（均一次性探针，已清理，结论并入下表）。

| 结论 | 影响 |
|---|---|
| **Aether 有原生 `enum`**（推翻 P4 误记），`int(x)` 取整值、`x == Y` 值比较、`str(x)` 得 `Domain.GENERAL`、可放入 `list` 迭代 | 有值语义的枚举直接用 `enum X:`，不必再手写「普通类 + `__eq__`」 |
| **`??` 默认值运算符可用**（`self._acc.get(key) ?? 0.0`、`get(key) ?? 0`） | 「可空转非空」最简洁写法；比 if/else 两支干净 |
| **类型窄化不跨变量赋值传播**（P4 已踩，P5 再踩）：`streak = d.get(key)` 后 `if streak == null: streak = 1` **不会**把后续 `streak` 窄化成 `int` | 判空后**重新赋给显式带类型变量**（`prev: int = cur`）或直接用 `??` 默认值 |
| **可空值不能直接比较大小 / 参与算术**：`if streak >= 3`（`streak: int?`）、`acc + 1.0`（`acc: float?`）均报错 | 先 `?? 0` 拿到非空再算 |
| **`dict` 键类型元数固定**：`dict[(int,int),int]` 可用，但**无法承载 1..order 阶变长 tuple 键** | n-gram 索引改用字符串键 `"1\|2\|3\|"`（每 token 后补 `\|`，对正整数序列单射；可观测输出不变） |
| **嵌套 dict 是引用语义**：`bucket = d.get(key)` 取出的内层 dict 直接 `bucket[nxt] = ...` 会写回外层 | 内层 dict 可直接改，无需回写；但要先判空再取 |
| **`round()` 是银行家舍入，与 Python 逐位一致**：`340.5→340`、`473.5→474`、`2.5→2`、`3.5→4` | §4.5.2 表落地用 `int(round(...))`，两侧同口径 |
| **float 运算与 Python 逐位相同**：`p_step_ms` 7 个值、α 加权累加 5 个值两侧逐字符相同 | 验收直接 `str(float)` 精确比对，无需位模式编码 |
| **模块搜索根 = 入口脚本所在目录**（P4 结论再验）：`spec/_smoke_dp.ae` 里 `import draft_policy` 报「在 …\spec 中查找了 draft_policy.ae」 | 测试/冒烟脚本必须与目标模块同目录（`specdecode/` 下） |
| **`str.join` 可用**：`",".join(["x","y","z"])` → `x,y,z` | 列表压串直接用 |

### 第七轮（P6：接线）新增的坑位

本轮是 Python 侧接线，坑位不在 Aether 语言层，而在**「控制面与调度器的时间差」**上。
共同特征：**全都不报错**，只表现为「效果差一点」或「随机失败」。

| 结论 | 影响 |
|---|---|
| **`_finish_decode_work` 里不许重算 `tier`/`position`**：回填时 `generated_ids` 已变长、α 刚被 `record` 改过，重算会记到**另一个桶** | 决策时把 `(tier, position)` 塞进 work（`work.spec_meta`），回填按 row 取用；兜底才重算 |
| **提案器必须每请求一份，不能共享实例**：n-gram 索引的内容就是「该请求的上下文」，共享会让 A 的续写污染 B | `ProposerSet` 收 **factory**（`for_request()` 每请求调一次）而非实例；形态 A 用 `per_request=` 钩子注入 |
| **`_ensure_decode_blocks_extra` 必须在算出 `k_max` 之后调**：基类按 `cached_tokens+1` 预留，一次前向要吃 `k_max+1` 位 | 先算 `k_max` → 再预留 `cached_tokens+k_max+1` → 再 `make_views` |
| **`record` 要毫秒、`_work_elapsed` 给秒** | 落点处 `* 1000.0`；差 1000 倍会让 α 与 `t_base` 全错 |
| **`__init__` 里必须先设 `spec_*` 字段再调 `super().__init__`**：基类末尾 `thread.start()`，调度线程立刻可能进覆写版方法 | 字段未就位直接炸；基类不碰这些名字，提前赋值安全 |
| **`domain` 必须在 `super()._submit_request()` 之前算好、之后立刻赋上** | 入队后调度线程随时取走 request；`test_domain_tagged_before_enqueue` 是唯一能盯住该竞态的写法 |
| **并发测试要「制造同批」，不能靠时序猜**：先提交的请求可能已单独成批跑完，断言测的变成抢占时序 | 加可观测同步点（本例 `decode_steps_total` 轮询）再提交第二个请求 |
| **间接依赖会挡住整个 collection**：`deepinfer/moe/deepseek_v2_runtime.py:41` 的 `accelerate` 一缺，`tests/apps/` 全 ERROR | 判断「有无回归」前先 `--collect-only`；本轮为此补装 `accelerate 1.16.0` + `psutil` |

> 换行口径更正：P5 §九那张表写「全部 LF，CRLF=0」是**测量错误**。实测
> `git config core.autocrlf = true`，仓库就是 CRLF 工作区（`apps/paged_scheduler.py` 1381 行
> crlf=1381、本文 1084 行 crlf=1084、P5 自己的 `draft_policy.ae` 359 行 crlf=359）。
> 正确写法：`grep -c $'\r' <file>` 与 `wc -l <file>` 相等即 CRLF。

### 第八轮（P7：采样面）新增的坑位

本轮坑位分两类：一类在**概率上**（写错了不报错、只让分布悄悄变形），一类在**随机源上**
（写错了任何单测都不会红）。按重要性排序：

| 结论 | 影响 |
|---|---|
| **`min(1, p(d)/q(d))` 在确定性提案器下等于「全接受」**：它的前提是「先以 q(d) 概率抽到 d」，而 d 是确定性给出的 | 取 `p(d)` 本身；写成 `min(1,p/q)` → 零纠正、分布等于草稿分布、采样温度失效、不报错 |
| **`torch.Generator()` 的默认种子是固定常数 `67280421310721`**：不显式 `seed()` 时每个新实例从同一串数开始 | `seed=None` 必须显式 `generator.seed()`。否则多 worker 抽出**完全相同**的接受-拒绝序列 → 跨请求相关性，且**任何单测都不会红**（单测 rng 都带显式 seed） |
| **`spec_sampling` 不许拆成两个开关**：只开计划侧 → 分布有偏；只开验证侧 → 永远 k=0 | 生产入口用**单个构造参数**同时打开两侧，计划侧与验证侧读同一字段；`plan_k(allow_sampling=)` 默认 False（它是「责任开关」不是性能旋钮） |
| **端到端统计检验的噪声底高于信号时，拆命题，别调阈值**：本测试台 `TVD(base, base)` n=64 就有 0.5 | `sample_chain` 的精确性用 1e5 次逐桶对拍（纯函数）；调度器侧只证明「喂的是 target 的 p」（monkeypatch 抓参 + `allclose`） |
| **统计类用例必须每个观测点一个新调度器**：α 落在「已生成长度」的位置桶，一个请求跑完后桶 0 的 α≈0，`resolve_tier` 把后续请求降到 FALLBACK | 否则「跑 N 次统计采样步数」会看到 `sampled_steps ≪ N`——那不是 bug，是 α 在学习 |
| **低温下 p 退化成 one-hot，采样断言变空测**：本测试台 logit top1−top2 间距实测 **23.34 nats** | T ≤ 2 时支撑集只有 1 个 token，拒绝采样与 argmax 行为完全一致；要看到散布须 T ≥ 4（用例用 T=8，p(top1)=0.511） |
| **构造证据的代码本身也会说谎**：`[TorchRng().uniform() for _ in range(8)]` 是 8 次**首抽**，不是「单实例不推进」 | 能变红的用例不等于红得对；必须读失败信息，确认它红在你以为的地方 |
| **`torch.rand(())` 与 `torch.rand((1,))` 推进同一状态、序列相同** | 0 维不特殊；别以为 0 维不消耗随机数 |
| **`_accept_token` 会把 eos 也 append 进 `generated_ids`**（`apps/paged_scheduler.py` L432-448） | 「第一个 decode token 是 eos」会得到长度 2 的序列，`generated_ids[1] == 63` 是合法样本；写断言时别假设「非 eos」 |

### 第九轮（P8：双分布拒绝采样）新增的坑位

本轮坑位的共同特征比 P7 更进一步：**写错了连「分布偏了」都看不出来**——因为常见的测试例子
（p 只在草稿位上有质量、q 与 p 支撑集相同）上，正确写法与错误写法的输出**恰好相同**。

| 结论 | 影响 |
|---|---|
| **`Σmin` 与 `Σ(p−q)⁺` 必须是同一个量**：残差归一化的分母只能由 `clamp(p−q, min=0).sum()` 得到，不能另算 `1 − Σmin` | 两条式子只在实数上恒等；float32 下各自算一遍就有微小差额，对消不成立、分布偏一点点、**没有任何断言会红** |
| **输出对不代表接受对**：被拒后从残差重采可能恰好抽回同一 token | `m` 是喂给 `policy.record` 的加速率分子。把纠正算成接受 → α 虚高 → `resolve_tier` 把 k 调大 → 实际收益下降，不报错。断言必须查 `m`，不能只查 `tokens` |
| **会写源文件的验证脚本被强杀会污染基线**（本轮最严重一次事故） | 5 条变异 × 全量用例 > 工具 120s 时限 → 进程在 subprocess 运行期间被杀 → `finally` 没跑 → `spec_sample.py` 留在变异体状态；**下一次运行又把那个坏版本当成 `original`**，于是「原文校验」通过、后续变异全在错基线上跑。防护：`.spec_sample.py.orig` 备份 + 启动时发现残留备份则以备份为原文 + 6 个 `SENTINELS` 锚点各须出现一次 + 每条变异后比对 sha256 + `atexit` + SIGTERM/SIGBREAK 转 `SystemExit` 让 `finally` 有机会执行 |
| **词表不一致只能补零，不能裁剪** | 7B `152064` vs 3B `151936`，差 128 行。裁剪丢 p 的尾部质量（真偏差）；补零后 `min(0,q)=0` 自动计入拒绝概率，恰好正确。用 `max` 而非 `min` 算宽度是**静默截断** |
| **变异片段不能写成 `bytes` 字面量** | `b"…# 中文注释…"` 直接 `SyntaxError: bytes can only contain ASCII literal characters`。用 `str` 存片段、运行时 `encode("utf-8")`；并按 `b"\r\n" in original` 决定是否 `replace("\n","\r\n")`，否则在 CRLF 文件上锚点全不命中（表现为「变异全部 SKIP」，不是红） |
| **「随手挑个例子」钉不住分布差异**：`p=[0.2,0.8]` / `q=[0.9,0.1]` 下，`norm((p−q)⁺)` 与 δ 版残差 `norm(p 去掉 d)` 归一化后**都是** `[0,1]` | 挑例子必须让两种残差**给出不同答案**：改成分三类 `p=[0.2,0.5,0.3]` / `q=[0.6,0.1,0.3]`，`(p−q)⁺` 只在 token 1 非零（纠正确定），δ 版会有 37.5% 落 token 2。docstring 里的手算必须与断言同一例 |
| **两套归一化不许互相退化**：给 δ 版加 `q` 参数、或在双分布版里「缺 q 就退回 δ」都看起来很自然 | 前者等于埋 P7 那个「全接受」地雷；后者会让 `draft_probs` 用完时**多吐一个位置**（3 位 draft / 2 个 q → 长度 3 而不是 2）。`test_two_dist_never_degrades_to_delta_when_draft_probs_run_out` 同时在查长度与 `m` |
| **文档里的自指数字写一次就错一次**：`HANDOFF_P7.md` §13 记「本文 27502 B / 509 行」，自查实测 27551 / 514；改成 27551 再量又变 28051 | 「写数字的动作本身改变数字」。交接文档一律不记自身尺寸；要记就记**别的文件**的。同表还犯了第二个错：**数的是换行符个数，列名却写成「CRLF」**——列名与度量必须同时写清（实测全仓 `*.py`：279 纯 CRLF / 33 纯 LF / 0 混合，那 33 个 LF 恰好是本项目新写的文件） |

> 换行口径补充：`git config core.autocrlf = true` → 索引统一成 LF，故本项目新增文件
> 是纯 LF 而存量文件仍是纯 CRLF，**功能与 diff 都不受影响，不要为了「统一」去改换行**。

### 第十轮（P9：Linux 落地）新增的坑位

证据脚本：一次性探针放在会话 scratchpad（`probe_lang.ae`、`probe_sep/main_{a..m}.ae`），结论并入下表，不进仓库。

| 结论 | 影响 |
|---|---|
| **`"E:/Temp/..."` 在 Linux 上是相对路径**：`os.mkdir` / `save_profile` / `os.remove` 会在 cwd 下**静默**建出（或删掉）`E:/Temp/13567/...` 目录树，不报任何错 | 临时目录一律 `os.join(os.tempdir(), ...)`。扫硬编码路径要用 `grep -rnE '"[A-Za-z]:[/\\]'`，只 grep `X:/DeepInfer-ECS` 会漏掉 `E:/Temp` 这一类（P9 就漏了 4 处） |
| **基准里存了 `str(Path)` 的原串，基准就绑死了生成它的平台**：Windows pathlib 给 `\`，POSIX 给 `/`；`str(KeyError(m))` 是 `repr(m)`，Windows 路径的每个 `\` 还会被翻倍 | 要比「语义路径」时，把**基准**改写成本机呈现，别在实测一侧剥根或折叠分隔符——那两刀会放过「回显相对路径」「分隔符写重」「少一次转义」三类改错（论证与变异见 P9 节） |
| **编译器先检查所有类的 `__init__`，再检查各模块顶层代码**：没写类型注解的模块级变量（本模块的、别的模块的、标准库的）在 `__init__` 里都读不了 | 本模块的报错一直是准的；跨模块的原来报成「模块 X 中没有 'Y'」，已修（§二 表）。模块级常量一律带类型注解；普通方法里读没有问题（它们在顶层代码之后才检查） |
| 移植层**首次**用到、均实测可用：`os.path.sep`（`/` 或 `\`）、`os.tempdir()`（Linux 上 `$TMPDIR` 或 `/tmp`）、`os.path.relpath`、`while true:` + `break`、形参重新赋值 | `os.sep` 不存在，分隔符只在 `os.path.sep` |
| 字符串的 `find(sub, start)` / `len()` / 切片 `s[a:b]` / 下标 `s[i]`（返回字符，`str()` 后再比）**都按字符计**，不按字节 | 写字符级扫描器（`relocate`）可以直接用，中文不会错位 |
| **潜在分叉（未修）**：Python 的 `GGUFIndex` 存 `Path(path)`，会把 `/a//b` 规范成 `/a/b`、去掉 `.` 段与末尾 `/`；Aether 版存原串 | 夹具路径全是规范形，所以没有一条断言碰得到；传入非规范路径时两侧回显不同。要修得配套新基准，而 gguf_index 的 oracle 依赖 numpy + gguf，本机没有，留待有环境时一起做 |
| 本机 2 核、Go 构建缓存已热时，单脚本编译 + 运行 **2–8 s**，全量 22 脚本 **83 s**；改了标准库、重编编译器后的首轮全量 **51 s**（18 个脚本重新编译）；`moe/mutation_check.py` 七个变异全程 43 s；Aether 自己的 `go test ./...` 是大头，**461 s**（`cnn` / `gpt` 两个示例吃满 2 核、RSS 600 MB+） | CLAUDE.md 估的「单文件 1–4 min、全量 25–40 min」偏高一到两个数量级，变异检验可以放心全量复跑；`go test` 别和别的编译并行跑，2 GB 内存会进 swap |
| `aether/` 整棵树不在 git 里（`git status` 是 `?? aether/`） | 会写源文件的变异脚本被强杀后**没有版本控制可回滚**——这正是 `moe/mutation_check.py` 本轮补落盘备份的原因 |
| Aether 仓库自己的 `cmd/aether` 的 `TestURIPath` 在 Linux 上红：用例写死 `E:\aether\中文 目录\x.ae`，而 `\` 在 Linux 上不是分隔符 | 与本轮改动无关——在干净的 HEAD（`21a3da8`，`git archive` 导出）上同样红、报错逐字相同。是 Aether 仓库自身的 Windows 假设，本轮没动 |

### 第十一轮（P10：spec_decode）新增的坑位

证据脚本：一次性探针放在会话 scratchpad（`sd_explore/probe_sd.ae` 等），结论并入下表。本轮**没有改 Aether**
（`~/aether` 与 P9 结束时相同），缺的东西都是移植层自己的缺陷。

| 结论 | 影响 |
|---|---|
| **函数类型的「可空」要加括号**：`fn(any) -> P?` 是「返回可空 P 的函数」，可空的函数要写 `(fn(any) -> P?)?`，调用前先 `!` 取出 | `ProposerSet(per_request=None)` 的移植写法；写错时报「参数默认值：类型不匹配，需要 fn(any) -> P?，实际是 null」 |
| 列表切片 `xs[a:b]` **是拷贝**（对结果 `append` 不改原表），越界**自动截断**、`a > b` 给空表，与 Python 一致（实测） | `draft[:m]` 后再 `append(bonus)`、`script[start:start+k]` 可以直接照搬；Go 切片那种「共享底层数组、append 覆写原表」的坑在这里不存在 |
| 内建下标越界的文案是中文「列表下标 9 超出范围（长度为 4）」，CPython 是 `list index out of range` | 要逐字对齐时先判下标、按 CPython 原文 `raise IndexError(...)` |
| `if x != null and false:` 仍然把 `x` 窄化成非空、且块永不执行 | 写「让某个分支失效」的变异用它；`if false:` 会因为失去窄化而编译失败 |
| 测试里**没包 `try` 的调用**一抛异常，整套测试中断、没有汇总行，其余各段的结果一起丢 | 驱动型 / 别名型检查一律包 `try`，把异常记成本段每条断言的失败，标签集合保持不变——否则变异检验只能判 INVALID（本轮首跑就有 2 条） |
| **带状态的被测函数，单次调用的矩阵看不见「有没有碰状态」**：`plan_k` 提前返回时不调 `k_for`，这件事 3600 格矩阵一条都测不到 | 必须有操作序列轨迹，而且要先证明轨迹本身有判别力：对照组的结尾必须不同（初版两组都是 3，等于没测） |
| 同一个键上，`k_for` 的 8% 迟滞会把 `t_base` 漂移完全压住 | 想观察 `t_base` 对 k 的影响，每步换一个新键、看**第一次**调用 |
| 「P5 的 169 条全绿」不等于「P5 的模块对齐了原版」：它只钉住了 oracle 当时导出的那些输入；`t_base` 参与 `k_for` 这件事，P5 的轨迹恰好没让任何一次选择翻转 | 下游模块的移植会用新输入重新探一遍上游；红了先查上游，别急着改下游去迁就（本轮的 170 条全在上游） |
| 跨模块读 enum 再落成模块级常量：`DOMAIN_GENERAL: int = int(draft_policy.Domain.GENERAL)` 可用；带了类型注解，类的 `__init__` 里也能读（见 P9 坑位） | — |


### 第十二轮（P11：model_probe）新增的坑位

证据脚本：探针在会话 scratchpad（`readtext/`、`printable/`、`floatrepr/`），结论并入下表；
`~/aether` 的改动见 §二 表的 P11 四行。

| 结论 | 影响 |
|---|---|
| **`os.read_file` 悄悄去掉开头的 BOM、不校验 UTF-8、不转换换行**；Python `read_text(encoding="utf-8")` 保留 BOM（随后 `json.loads` 失败）、坏字节抛 `UnicodeDecodeError` | 原版凡是 `read_text` 的地方一律用 `os.read_text`。P1 的 `formats` 与 P2 的 `model_spec` 带着同一个潜在分叉，只是它们的基准里没有 BOM 文件——本轮一并改了 |
| Aether 的 `json.loads` 遇到字符串里的非法 UTF-8 **不报错**，换成 U+FFFD | 「`read_file` + `json.loads`」会把 Python 拒收的文件当成好文件；校验只能放在读那一步 |
| `UnicodeDecodeError` 是 `ValueError` 的子类（Python 与现在的 prelude 都是）：`except ValueError` 会把解码错误一起吞掉 | `formats._read_json` 原来正是这么写的；读与解析分开 `try`，读只接 `IOError`、解析只接 `JSONError` |
| **原版里同一个文件可能被读两次**：`model_probe` 读 `manifest.json`，`formats.detect_source_format` 再读一遍，二者用同一个编解码器 | 「是谁抛的」在输出里分不出来：针对前一个读者的变异若后一个读者会照样抛，就是等价变异；要测前一个读者，得造一个让流程在后一个读者之前返回的输入（本轮的 `man_bom` / `man_w4a16_bad_utf8`） |
| **找依赖别只 grep 4 格缩进**：`model_probe.py` 的 `from deepinfer.hugging_face import ...` 缩进 8 格，在函数里的第二个 `try` 中 | 用 `^\s+(import\|from)\b`；延迟导入照样决定「依赖是否已覆盖」 |
| `import a.b` 只绑定 `b`：类型注解写 `attrdict.AttrDict`，写 `core.attrdict.AttrDict` 编译失败 | 与 Python 不同（Python 里 `a.b.X` 照常可用） |
| `is T` / `!= null` 之后变量已经窄化，再写 `as T` / `!` 只产生「多余的转换 / 多余的 !」警告 | 本轮清掉 53 条；窄化在 `and` / `or` 的右操作数里同样生效（`items == null or len(items) != 1` 不用 `!`） |
| **Go 的 Unicode 表比 CPython 新**（本机 Go 1.27 是 Unicode 17.0，CPython 3.12 是 15.0）：`unicode.IsPrint` 与 `str.isprintable()` 在 10615 个码位上不同 | `isprintable` 已用差集表修正；其余按类别判定的方法（`isalpha` / `isdigit` / `isspace` …）仍有同样的版本差，未修 |
| `chr(i)` 返回 `str`（Go 字符串）：代理区码位得到 U+FFFD，Aether 的串里放不下孤立代理 | 全码位对拍要跳过 D800–DFFF；JSON 里的 `"\ud800"` 两边也不同（见 P11 正文「留给后续的」） |
| `-0.0` **字面量**被 Go 常量折叠成 `+0.0`（P2 `gguf_table.ae` 已记）；运行时 `-z` / `float("-0.0")` 保得住符号 | 本轮写浮点探针时又踩了一次；`str(float)` 本身与 Python `repr` 一致（含 `1e16` → `1e+16`、`1e15` → `1000000000000000.0`、`5e-324`） |


### 第十三轮（P12：longctx_suite）新增的坑位

证据脚本在会话 scratchpad（`unipred/`、`pyrandom/`、`pyglob/`、`lc/`、`lcprobe/`），结论并入下表。

| 结论 | 影响 |
|---|---|
| Aether 的 `random` 是 Go 运行时的 PCG，与 Python 的随机流毫无关系 | 原版里凡是 `random.Random(seed)` 产出可观测内容的，用本轮的 `random.Random`（MT19937，与 CPython 逐位相同）；模块级 `random.random()` 等仍不等价 |
| prelude 里与 Python 同名的 `str` / `char` 判定原来是 Go 语义：`isalnum` 不认 `½²`，`isspace` 不认 `\x1c`–`\x1f`，`isdigit` 不认上标；`strip()` / `split()` 的空白、`lower()` 的 U+0130 与末尾 sigma 也不同 | 本轮已改成与 CPython 3.12 一致；`upper()` 一族、`splitlines()`、`int()` 去空白**还没改** |
| Go 的 RE2：`\w` / `\d` / `\b` 都是 ASCII，没有环视 | 原版 `re` 模式里有 Unicode 类或 `(?<!…)` / `(?!…)` 的，手写扫描器，判据调 `isalnum()` / `isdecimal()`——不要直接搬进 `re` 模块 |
| 检查器把 `while true:` 之后**到不了的** `return x` 报成「变量 x 可能还没有被赋值」（错误，不只是警告） | 无限循环之后不写收尾的 `return`；检查器认得 `while true:` 不会落出去 |
| f-string 的花括号里不能写 `'...'`：单引号是字符字面量 | 先把值算到局部变量里再插值 |
| 接口方法声明不写 `self`（`def encode(text: str, …) -> …`），类按结构满足接口、不用声明 | 与 P6 `DraftProposer` 的写法一致 |
| 负数切片 `xs[:-3]` / `xs[-12:2]`、`round(x, 4)`（`ParseFloat(FormatFloat(x,'f',4))`，即 CPython 的正确舍入）、`sorted(key=…)` 的稳定性、`int(-2.7) == -2`：都与 Python 一致（实测） | 原版里依赖这些边界的写法（本模块的负 count、负正文长度）可以照搬 |
| 变异检验里的「等价变异」又出现一次：被改的值在下游被截断（`build_document` 只用 `body[:body_length]`） | 推 must / may 时要沿数据流走到**断言实际看到的那一段**，不只看函数调用关系 |


### 第十四轮（P13：cli/models）新增的坑位

| 结论 | 影响 |
|---|---|
| `pathlib.Path.rglob`（3.12）与 `glob.glob(recursive=True)` 是**两套规则**：前者带点文件、进点目录、不跟随符号链接目录；后者默认跳过点开头的名字、跟随指向目录的链接 | 移植时看清原版用的是哪一个；`cli/models` 用的是 `Path.rglob`，`longctx_suite` 用的是 `glob.glob` |
| 相对符号链接按**链接所在的目录**解析，不是按创建时的当前目录 | 夹具里的相对链接要从链接所在目录数层级；写错了链接就是断的，而断链在很多判定里和「不跟随」长得一样，测试会假绿（本轮的变异检验抓出来的） |
| 用例名里别带临时目录名的任何片段（哪怕只是后 8 位） | 基准就不幂等了；判据是「同一 oracle 连跑两次 sha256 相同」 |
| Python 的 `SystemExit` 不是 `Exception` 的子类，Aether 没有 `BaseException` 这一层 | 移植层自定义的 `SystemExit(Exception)` 会被 `except Exception` 接住；包装层只接具体的异常类型（本轮是 `TransportError`），才能和原版一样放它过去 |
| `os.setenv(k, "")` 与 Python 的「未设」不同，但原版只要是 `os.environ.get(k)` 再看真假，两者就等价 | 测试用空串代表未设；要真区分时 Aether 还缺 `unsetenv` |

---

## 三、「性能一模一样」的可达边界

这是需要如实说明的部分。

### 不可达的原因（不是工作量问题，是能力缺失）

原仓库的性能来源于 11 个手写 CUDA kernel，位于 `kernels/`：

```
qwen2_gqa_decode.cu                  qwen2_gqa_decode_256.cu
qwen2_paged_gqa_decode.cu            qwen2_paged_gqa_decode_fp8.cu
qwen2_paged_gqa_decode_int8.cu       qwen2_w3a16_gemv.cu
qwen2_w3a16_tiled_prefill.cu         qwen2_w4a16_batched_gemv.cu
qwen2_w4a16_gemv.cu                  qwen2_w4a16_tiled_prefill.cu
qwen2_w4a16_tiled_prefill_tc.cu
```

而 Aether 的 GPU 后端是一份固定的 OpenCL C 内核算子集合（约 25 个基本运算），
按 `docs/深度学习.md` 的说明：

- 张量**只有 float32**（BF16/F16 读入时就转 float32），没有 FP16/BF16 计算路径；
- 没有挂载自定义 kernel 的接口，无法把 `.cu` 里的 W4A16/W3A16 手写 GEMV、
  paged GQA decode、CUDA Graph 捕获搬进去；
- 没有 NCCL / `all_to_all_object` 之类的集合通信。

这两点直接决定了：**量化 GEMV 的 throughput、paged attention 的 decode 延迟、
CUDA Graph 消除的 launch 开销、多卡集合通信带宽，在 Aether 里都无法复现。**
这是数学上不可达，而非优化不够。

依赖 torch 的 Python 代码：**134 个文件 / 41,247 行**（不含 `pypi/` 镜像副本）。

另外，`transport.py` 里的 `TorchCollectiveAllToAll` 无法移植——它唯一实现就是
`torch.distributed.all_to_all_object`。这一点已在 `aether/ecs/transport.ae`
文件头书面注明，集合通信由外部承担（`ResilientAllToAll` 的降级/重试策略已完整
移植，可以直接套在别的 backend 上）。

### 可达的部分

`deepinfer/ecs/` 整个目录是**纯 CPU 策略层**，不含任何张量运算，只有整数/浮点
记账、字典排序、哈希、二进制打包。这一层：

- 行为可验证到逐字节；
- 性能由 Python 解释器开销主导，Aether 编译成 Go 后**只会更快，不会更慢**；
- 已全部移植完成（controller / transport / worker_pool）。

同样属于「算法与策略，无 CUDA 依赖」的模块，按同一方法逐个推进。当前状态
（行数为 Python 源文件行数）：

| 模块 | 行数 | 状态 |
|---|---|---|
| `deepinfer/moe/memory_backend.py` | 188 | ✅ 已移植（188 条断言） |
| `deepinfer/moe/layout.py` | 42 | ✅ 已移植（32 条） |
| `deepinfer/quantization/formats.py` | 186 | ✅ 已移植（64 条） |
| `deepinfer/engine/metrics.py` | 178 | ✅ 已移植（14 条） |
| `deepinfer/attrdict.py` | 118 | ✅ 已移植（43 条） |
| `deepinfer/quantization/pyrepr.py` | — | ✅ 已移植（33 条） |
| `deepinfer/ecs/core.py` | 263 | ✅ 已用纯 Aether 实现替代 |
| `deepinfer/environ.py` | 235 | ✅ 已移植（1204 条断言，59 条目 × 17 输入完整矩阵） |
| `deepinfer/moe/olmoe_spec.py` | 89 | ✅ 已移植（455 条断言；`GGUFIndexLike` 接口切断传递性阻塞） |
| `deepinfer/moe/gguf_split.py` | 186 | ✅ 已移植（156 条断言；`os.listdir` / `os.glob` / `os.path` 齐全） |
| `deepinfer/moe/expert_worker_pool.py` | 161 | ✅ 已移植（877 条断言；`PendingRemoteChunk` 鸭子类型写成接口） |
| `deepinfer/model_spec.py` | 405 | ✅ 已移植（7126 条断言；`torch.dtype` 分离成 `_Dtype` 哨兵） |
| `deepinfer/hugging_face/qwen2_config.py` | 24 | ✅ 已移植（204 条断言；15 条用例逐字比对报错文案） |
| `deepinfer/moe/gguf_table.ae`（数值层） | 1690 | ✅ 已移植（24 种量化 + F32/F16/BF16，104 组逐位一致；`test_gguf_table.ae` 959 条断言） |
| `deepinfer/moe/gguf_index.py`（表头层） | — | ✅ 已移植（`gguf_index.ae` 671 行，1708 条断言；5 个变异全部精确命中） |
| `deepinfer/engine/engine_type.py` | 17 | ✅ 已移植（34 条断言；5 个变异 5/5 命中） |
| `deepinfer/moe/span_index.py` | 138 | ✅ 已移植（47 条断言；8 个变异 8/8 命中，含内部状态快照） |

P1 第二轮十个模块 + P2 的模型描述层**已全部移植完成**。原先判断为「唯一实质性
阻塞」的 `gguf_index.py` 已整体解封：数值部分（张量反量化）由 `moe/gguf_table.ae`
以逐位复刻方式解决——24 种 GGML 量化格式 + F32/F16/BF16，26 格式 × 4 seed
共 104 组与 gguf-py 输出逐位一致；表头解析部分由 `moe/gguf_index.ae`（671 行）
完成，并对 30 个错误分支逐字比对文案。全程纯标准库，不依赖 numpy / gguf 运行时。
详见 `aether/HANDOFF_P3.md`。

P2 的 `model_spec.py` 之前因为 `import torch` 挂在表里，实际拆分后发现那行只用
于 dtype 映射：`torch.float16` / `bfloat16` / `float32` 三个对象在本模块里**从不
参与数值运算**，只被比较和 `str()`。所以用一个 `_Dtype` 哨兵类（持名字、可
`str()`）就完全替代了，不需要任何张量库。`qwen2_config.py` 是同批的 24 行薄封装，
一并完成。

这些都是「可以做到行为一模一样」的范围。

### 分界建议

```
┌─────────────────────────────────────────────────────────┐
│ 可 100% 等价移植（策略 / 调度 / 布局 / 格式 / 指标）      │  ← ECS 三件套已完成
├─────────────────────────────────────────────────────────┤
│ 可等价但需重写数值路径（算子用 Aether 张量 API 表达，      │
│ 性能由 OpenCL 内核决定，与 CUDA 实现必然有差距）           │
├─────────────────────────────────────────────────────────┤
│ 不可等价（自定义 .cu kernel、CUDA Graph、NCCL、量化       │
│ GEMV 指令级优化、FP16/BF16 计算）                        │
└─────────────────────────────────────────────────────────┘
```

如果目标调整为「策略层行为完全一致 + 数值路径功能正确」，则整条链路都可以移植；
如果坚持「性能一模一样」，则必须保留 torch/CUDA 侧的张量执行，Aether 承担外层
编排——这也是 `ecs` 这一层能严格对齐的原因：它本来就是编排层。

> **P6 不改变这条边界**。接线完成意味着「控制面已能在真实调度器里端到端做决策」，
> **不等于**「300 TPS 已达成」：真加速仍取决于数据面的 1B-Q4 草稿前向与拒绝采样，
> 二者都在上图的「不可等价」一档里。本轮的形态 A 恰恰是**零加速**的等价性证明装置。

> **P7 也不改变这条边界，但它把「300 TPS」这道题的措辞修准了一处**：P6 §1 把「拒绝采样」
> 归到「属数据面」是不准确的——拒绝采样是**纯控制面算法**（给定 p 与草稿做判定），P7 的
> 292 行里没有一行 kernel，已在本轮完成。它带来的变化是**覆盖面**而不是**量级**：
> 在此之前 `temperature > 0` 的请求（≈真实 chat 流量的绝大多数）根本进不了推测路径；
> 现在能进了，但确定性提案器下收益只有 ≈**1.25 token/前向**。
> 真正的 300 TPS 仍只能来自 **形态 C（1B-Q4 草稿前向）**——那一条在「不可等价」档里。

> **P8 之后，控制面这条线已经拉到头了。** 双分布拒绝采样把「草稿是从分布 q 采样」这个
> 真实前提补上了，算法侧**没有剩余欠账**：有了 q，收益就从 δ 版的 `p(d)`（0.1~0.4）变成
> `1 − TVD(p, q)`（草稿越准越接近 1，α=0.7 时每前向 ≈3.3 token）。
> **但本机给不出 q**：RTX 3050 Laptop 4096 MiB，形态 C 需要 4982 MB；
> 「草稿放 CPU」被 `DRAFT_STEP_MS = 0.07 ms/步` 的预算否掉（慢两个数量级，收益转负）；
> 仓库里也没有第二个模型前向设施。所以 **300 TPS 现在的唯一前置是显存，不是代码**：
> 换卡 / 压到 7B+1B / 或按层 offload 三者之一，之后接线的活是「把 1B 前向的 logits 喂进
> `sample_chain_two_dist`」——那一步的准备已经做完了。


---

## 四、文件清单

```
aether/
  ecs/
    controller.ae         ECS 控制器（热度/分层/LRU/chunk/profile/Prometheus）
    ecs_core.ae           C++ 策略核的 Aether 实现（8 个函数，浮点位模式对齐）
    transport.ae          路由 + all-to-all + 二进制协议
    worker_pool.ae        多设备运行时工作池
    test_controller.ae    19 条断言（断言级：结论对）
    test_controller_trace.ae  102 条断言（轨迹级：47 步逐步状态，过程也对）
    test_ecs_core.ae      97 条断言（ecs_core.cpp 转写基准，double 位模式比对）
    test_transport.ae     87 条断言
    test_worker_pool.ae   53 条断言
    oracle_transport.py   Python 策略层 oracle（仅标准库）
    oracle_controller.py  直 exec controller.py 源码（注入直译核）导出 47 步轨迹
    oracle_ecs_core.py    ecs_core.cpp 的逐行 Python 转写（无编译器环境的等价路径）
    expected_transport.json  oracle 导出的 packet hex 基准
    expected_controller.json  47 步轨迹的两条基准（use_cpp=True / False）
    expected_ecs_core.json    8 个函数的 double 位模式 + 整数结果基准
    _probe_bits.ae / _probe_keys.ae  语言探针：double 位模式、JSON/dict 键序
    dump_prom.ae          Prometheus 文本导出小工具
  core/
    attrdict.ae           属性字典（嵌套包裹 / + 与 | 合并 / repr）
    oracle_attrdict.py    exec 原版源码生成基准（注入 typing_extensions 桩）
    expected_attrdict.json
    test_attrdict.ae      43 条断言
    _probe_*.ae           语言行为探针（cast / 顺序 / 类型）
  engine/
    metrics.ae            指标聚合
    oracle_metrics.py
    expected_metrics.json
    test_metrics.ae       14 条断言
    engine_type.ae        引擎类型枚举（3 成员 + zero_overhead 属性 + 按值/按名查表）
    test_engine_type.ae   34 条断言
    mutation_check_engine_type.py  5 条语义变异（5/5 命中）
  moe/
    layout.ae             专家布局（dense/moe 拆分、层判定、专家计数）
    memory_backend.ae     专家传输后端（零拷贝 / 拷贝式 / 能力探测 / describe）
    olmoe_spec.ae         OLMoE 结构描述（GGUF 元数据校验 / MoE 层识别 / GQA 分组）
    oracle_layout.py
    expected_layout.json
    test_layout.ae        32 条断言
    oracle_memory_backend.py
    expected_memory_backend.json
    test_memory_backend.ae  188 条断言（11 步 + 5×4 步完整操作轨迹）
    oracle_olmoe_spec.py  gguf_index 用桩替换后 exec 原版
    expected_olmoe_spec.json  23 spec + 20 错误 + 8 纯属性用例
    test_olmoe_spec.ae    455 条断言
    gguf_split.ae         GGUF 分片发现（命名规则 / 序号连续性 / 跨分片张量定位）
    oracle_gguf_split.py  GGUFIndex 用桩替换后 exec 原版
    expected_gguf_split.json
    test_gguf_split.ae    156 条断言
    expert_worker_pool.ae 专家 worker 池（least_in_flight / round_robin / 聚合 / 幂等关闭）
    oracle_expert_worker_pool.py  PendingRemoteChunk 用桩替换后 exec 原版
    expected_expert_worker_pool.json  23 个用例 × 六段观察面
    test_expert_worker_pool.ae  877 条断言
    span_index.ae         文本跨度索引 + 上下文装配（倒排检索 / 长度归一打分 / provenance）
    expected_span_index.json  24 段基准（含内部状态快照 internal_lengths / internal_postings）
    test_span_index.ae    47 条断言
    mutation_check_span_index.py  8 条语义变异（8/8 命中，二进制读写 + sha256 还原）
    _probe_lang.ae        上一轮语言坑位证据脚本
    _probe_pool.ae ~ _probe_pool11.ae
                          本轮语言探针：接口匹配矩阵 / 可写 prop / 字段与方法同名 /
                          list 泛型不变性 / type_name(null) / JSON 保序
  quantization/
    formats.ae            量化格式定义与尺寸计算
    pyrepr.ae             Python 兼容的 repr/JSON 视图
    oracle_formats.py / oracle_pyrepr.py
    expected_formats.json / expected_pyrepr.json
    test_formats.ae       64 条断言
    test_pyrepr.ae        33 条断言
  specdecode/
    draft_policy.ae       三级草稿门控策略核（α 在线估计 / k 自适应 + 8% 迟滞 / 域分类 /
                          冷却状态机 / n-gram 索引）；源自《300tps-融合方案》§4.5 控制面
                          （P10 修正：k_for 用当前 t_base、n-gram 同频决胜不再用 -1 哨兵）
    test_draft_policy.ae  169 条断言（含 §4.5.2 表 18 格整数复现）
    mutation_check_draft_policy.py  11 条语义变异（11/11 命中，二进制读写 + sha256 还原；
                          P10 同步了 3 个锚点）
    expected_draft_policy.json  12 个顶层基准键（doc_table / kstar / tier_cases / policy_trace / ngram …
    spec_decode.ae        推测解码控制面（P10）：match_prefix / plan_k / resolve_tier / plan_batch_km1 /
                          DraftProposer 接口 + Null / Ngram / Scripted 三个提案器 / ProposerSet /
                          accepted_and_bonus
    test_spec_decode.ae   5749 条断言（14 段；e2e 与 pset 的驱动与 oracle 逐行同构）
    expected_spec_decode.json  oracle_spec_decode.py 生成（782846 B，meta 记两个源文件 sha256）
    mutation_check_spec_decode.py  18 条语义变异（must / may 段级判据，18/18 通过；落盘备份 +
                          哨兵 + sha256 + SIGTERM）
  oracle_spec_decode.py   按路径 exec 原版 spec_decode.py + 生产版 draft_policy.py（空命名空间包占位，
                          零桩，断言不拖进 torch，不写 .pyc）
  oracle_draft_policy.py  方案 §4.5 的可执行规格（非转写；内建 §4.5.2 表 18 格自证）
  oracle_engine_type.py   exec 原版（纯标准库，零桩）导出 enum 可观测面基准
  expected_engine_type.json  9 组语义（members / order / value_of / invalid / eq / identity / hash）
  oracle_span_index.py    注入 torch 桩后 exec 原版（并注册 sys.modules 供 dataclass 解析注解）
  environ.ae              环境变量注册表（Registry + EnvVar，59 条目）
  oracle_environ.py       纯标准库 oracle（exec 原版源码，绕开包 __init__ 的 import torch）
  expected_environ.json   59×17 + defaults + cache + cross_dep + errors 基准
  test_environ.ae         1204 条断言
  model_spec.ae           模型族抽象（5 族适配器 / 33 字段 ModelSpec / dtype 哨兵 / 校验 / to_*_config）
  oracle_model_spec.py    注入 torch + typing_extensions + attrdict 桩后 exec 原版
  expected_model_spec.json  20 段基准（parse 78 条含 22 条错误文案；reprs 12 条）
  model_spec_fixture.json  load_model_spec 读盘用
  test_model_spec.ae      7126 条断言
  _smoke_model_spec.ae    独立冒烟入口（5 个族的 model_types + families 列表）
  hugging_face/
    qwen2_config.ae       Qwen2 config 兼容封装（model_type 前缀校验 + 委托）
    config.ae             load_hf_model_config：架构注册表 + qwen2 族委托 + deepseek_v41 构建器（P11）
  oracle_qwen2_config.py  复用 oracle_model_spec 的桩，exec 原版（Path / f-string 原文取基准）
  expected_qwen2_config.json  3 ok（整树）+ 12 err（文案逐字）
  test_qwen2_config.ae    204 条断言
  model_probe.ae          模型目录 / 量化 checkpoint 的静态能力探测（P11）
  pypath.ae               str(Path) / suffix / join / parent 的 POSIX 规则（P11）
  pyvalue.ae              JSON 值上的 Python 语义：str / repr / bool / == / list / int（P11）
  oracle_model_probe.py   torch 桩后 import 原版 model_probe / hugging_face / 注册表，夹具树逐字节入基准
  expected_model_probe.json  133 个探测 + 51 棵树 + 16 路径 + 10 后缀
  test_model_probe.ae     2022 条断言
  mutation_check_model_probe.py  28 条变异（常驻，备份 / 哨兵 / sha256）
  longctx_suite.ae        长上下文大海捞针题集（P12；分词器注入）
  moe/latent_reread.ae    final_answer（P12；latent_reread.py 里唯一不碰 torch 的函数）
  oracle_longctx_suite.py exec 原版；final_answer 用 ast 摘出单独 exec
  expected_longctx_suite.json  9 种子 × 题集 + 21 haystack + 51 line_start + 5 文档 + 215 打分
  test_longctx_suite.ae   378 条断言
  mutation_check_longctx_suite.py  27 条变异（常驻）
  cli/
    models.ae             选模型：预设 / repo:QUANT / 缓存查找 / meta 目录 / resolve（P13；网络是注入的离线传输）
  oracle_cli_models.py    exec 原版；urlopen 与 huggingface_hub 换成抛同一条消息的离线桩
  expected_cli_models.json  158 个用例（返回值或异常 / 打印 / HF_ENDPOINT）
  test_cli_models.ae      478 条断言
  mutation_check_cli_models.py  26 条变异（常驻）
  _archive/probes-dev/    开发期一次性探针（39 个）。含 P1 的 _probe_env /
                          _probe_env2（语言：bind / 静态工厂 / timedelta / Mutex /
                          getenv / int 解析、e.message 可写 / str(float) / nan·inf），
                          P2 的 _probe_p21~p29（parse 78 条快速比对、any 真值恒真 /
                          元组窄化 / int 边界 / repr 引号 / float 形态 / AttrDict 转换 /
                          dict.get / 跨目录 import），以及 _probe_p2~p20 / _probe_cap /
                          _probe_m / _probe_poly / _probe_prop / _probe_q /
                          _probe_repr~repr3 / _probe_z。不进回归、无人 import，仅作
                          历史留档，需要时可移回根目录复跑。
  PORTING_STATUS.md       本文
  HANDOFF_P6.md         P6 交接：控制面接线（§4.5.6 三个接入点）/ 两个不报错的 bug / 失败基线
  HANDOFF_P7.md         P7 交接：采样面（精确拒绝采样）/ Generator 默认种子 bug / 测试台统计不可行性
  HANDOFF_P8.md         P8 交接：双分布拒绝采样 / 形态 C 显存实测 / 变异脚本被强杀的事故与防护
  RECON_4_5_6.md        §4.5.6 接入点勘定报告（§7 为拍板结论与落地实测）
```

`aether/` 之外本轮新增（**P6 不产生 `.ae` 文件**，故上面的树只加了两个文档）：

```
deepinfer/engine/draft_policy.py        380 行  控制面生产正源（== oracle，唯一正源）
deepinfer/engine/spec_decode.py         310 行  k 规划 / 档位降级 / 提案器 / 接受前缀 / 回填
apps/spec_paged_scheduler.py            582 行  继承 + 覆写三个接入点（基类零改动）
tests/engine/test_draft_policy.py       240 行  12 用例（逐函数对拍 oracle）
tests/engine/test_spec_decode.py        313 行  31 用例
tests/apps/test_spec_paged_scheduler.py 392 行  15 用例（零回归 3 + 逐位等价 3 + 其余 9）
tools/fetch_wheels.py                   151 行  绕过 pip 403 的离线 wheel 抓取器
```

`aether/` 之外本轮新增（**P7 同样不产生 `.ae` 文件**，故上面的树只加了一个文档）：

```
deepinfer/engine/spec_sample.py         292 行  采样面：filtered_probs / sample_chain / TorchRng / SeededRng
tests/engine/test_spec_sample.py        328 行  21 用例（filtered_probs 4 + sample_chain 11 + 随机源 6）
```

P7 对既有文件的行数增补（原数字见上一段）：

```
deepinfer/engine/spec_decode.py         310 → 321 行（+11）  plan_k 加 allow_sampling 责任开关
apps/spec_paged_scheduler.py            582 → 634 行（+52）  spec_sampling / spec_rng / 采样分支 / status
tests/apps/test_spec_paged_scheduler.py 392 → 631 行（+239） 4 新用例 + 2 测试替身 + 口径校正
```

`aether/` 之外本轮新增（**P8 同样不产生 `.ae` 文件**——双分布拒绝采样是纯 Python 控制面，
CPU 可验，不需要 Aether 断言；故上面的树只加了一个文档）：

```
tests/engine/mutation_check_spec_sample.py 178 行  5 条语义变异（5/5 红，退出码 = 漏网数）
```

P8 对既有文件的行数增补：

```
deepinfer/engine/spec_sample.py         292 → 442 行（+150） sample_chain_two_dist + _pad_to / _common_support
tests/engine/test_spec_sample.py        328 → 567 行（+239） 新增整节「双分布精确性」8 条，21 → 29
```

P9（Linux 落地）的改动。**没有新增 `.ae` 文件，被测实现一个字节未动**，全部改在测试 / 脚手架 / Aether
本身。`aether/` 不在 git 里，改前版本以 `~/aether_plan.tar.gz`（部署时的整棵拷贝）为准——未改动的
文件与它逐字节相同，`diff -ru <解包目录>/aether aether` 即本轮全部改动：

```
moe/test_gguf_index.ae          956 → 1068 行（+112） 路径口径：relocate / localize / oracle_fix_dir / native_sep_of；5 处断言改比改写后的基准
moe/test_gguf_split.ae          649 →  731 行（+82）  同上（norm / raw 两种呈现）
quantization/test_formats.ae    777 →  822 行（+45）  ROOT 改 os.tempdir()；{ROOT} 之后的分隔符本机化
moe/mutation_check.py           438 →  564 行（+126） M6 / M7 + 落盘备份 / 哨兵 / sha256 / SIGTERM / 声明先算
run_tests.sh                     77 →   85 行（+8）   缺省 ~/aether/bin/aether，开跑前检查可执行
13 个测试脚本 + ecs/_probe_bits.ae      各 +3～+5 行  X:/DeepInfer-ECS → HERE（engine_type 用 os.dirname(HERE)）
ecs/test_controller.ae / test_controller_trace.ae / dump_prom.ae   E:/Temp/13567 → os.tempdir()
engine/ moe/ specdecode/ 下三个 mutation_check_*.py      各 +1 行  AETHER_BIN / AETHER_LIB 环境变量优先
```

`~/aether`（git 仓库，HEAD `21a3da8`，**改动未提交**）：

```
assets/lib/os/path.ae        32 →   34 行（+2）  sep: str
assets/lib/sys.ae            31 →   34 行（+3）  argv / stdin / stdout / stderr / platform 写明类型
assets/lib/latex.ae        2217 → 2217 行（±0）  FN_LETTERS: str
compiler/check_expr.go     3237 → 3244 行（+7）  moduleMember：跨模块「尚未定型的模块级变量」报准确的错
tests/run/29_init_module_vars.ae + .out      31 + 5 行（新增）
tests/errors/init_module_vars.ae             35 行（新增）
tests/errors/helpers/modvars.ae               4 行（新增）
```

P10（spec_decode）的改动。**`~/aether` 没动**；`deepinfer/` 与 `tests/` 下用户拷来的四个 Python 文件
一个字节未改（sha256 与拷入时相同）：

```
specdecode/spec_decode.ae                    201 行（新增）  spec_decode.py 的 Aether 版
specdecode/test_spec_decode.ae               618 行（新增）  5749 条断言
specdecode/expected_spec_decode.json         782846 B（新增，oracle 生成）
specdecode/mutation_check_spec_decode.py     254 行（新增）  18 条变异，must / may 段级判据
oracle_spec_decode.py                        641 行（新增）  exec 原版两个文件
specdecode/draft_policy.ae             359 → 378 行（+19）   k_for 用当前 t_base；同频决胜用 have_best；头注「三、P10 的两处修正」
specdecode/mutation_check_draft_policy.py  203 → 207 行（+4）  P9 +1（环境变量）、P10 +3（三个锚点随修正同步）
```

P11（model_probe）的改动。`deepinfer/` 一个字节未改：

```
model_probe.ae                               185 行（新增）  model_probe.py 的 Aether 版
hugging_face/config.ae                       538 行（新增）  load_hf_model_config + deepseek_v41 构建器
pypath.ae                                     80 行（新增）  str(Path) / suffix / join / parent（POSIX）
pyvalue.ae                                   245 行（新增）  JSON 值上的 Python 语义；repr 交给 str.pyrepr()
test_model_probe.ae                          255 行（新增）  2022 条断言
expected_model_probe.json                    254745 B（新增，oracle 生成，sha256 0f82e8435cd910df…）
oracle_model_probe.py                        512 行（新增）  import 原版 model_probe / hugging_face / 注册表
mutation_check_model_probe.py                336 行（新增）  28 条变异，must / may 段级判据
quantization/formats.ae                344 → 352 行（+8）    _read_json 用 os.read_text、读与解析分开接异常；safetensors 头用 os.read_bytes
quantization/pyrepr.ae                  99 →  72 行（−27）   _repr_str 交给 str.pyrepr()
model_spec.ae                         1073 → 1059 行（−14）  _read_text 用 os.read_text；_py_repr_str 交给 str.pyrepr()
```

`~/aether`（P11 部分，仍未提交）：

```
assets/rt/file.go                    +131 行   ReadText / utf8CodecOf / utf8FirstError
assets/rt/printable.go                106 行（新增）  PyIsPrintable（含 90 段差集表）/ StrIsPrintable / CharIsPrintable / PyReprStr
assets/lib/os.ae                       +3 行   read_text 绑定
assets/lib/prelude.ae                  +9 行   LookupError / UnicodeError / UnicodeDecodeError；isprintable ×2；pyrepr
tests/run/30_read_text.ae + .out      68 + 52 行（新增）
tests/run/31_isprintable.ae + .out    40 + 730 行（新增）
tests/run/32_pyrepr.ae + .out         36 + 15 行（新增）
```

P12（longctx_suite）的改动。`deepinfer/` 一个字节未改：

```
longctx_suite.ae                             476 行（新增）  longctx_suite.py 的 Aether 版（分词器注入：Tokenizer 接口）
moe/latent_reread.ae                         18 行（新增）  只有 final_answer（原模块其余部分是 torch 数据面）
test_longctx_suite.ae                        420 行（新增）  378 条断言
expected_longctx_suite.json                  189781 B（新增，oracle 生成，sha256 5137fb60da8d85b6…）
oracle_longctx_suite.py                      331 行（新增）  exec 原版 longctx_suite.py；final_answer 用 ast 从原版摘出
mutation_check_longctx_suite.py              268 行（新增）  27 条变异，must / may 段级判据
```

`~/aether`（P12 部分，仍未提交）：

```
assets/rt/pyunicode.go                235 行（新增）  PyIsAlpha/Decimal/Digit/Numeric/Alnum/Word/Space、PyLower（末尾 sigma）、split_whitespace 两向
assets/rt/pyunicode_tables.go        1730 行（新增，生成）  tools/gen_pyunicode.py | gofmt
tools/gen_pyunicode.py                 80 行（新增）  从 CPython 逐码位读表
assets/rt/pyrandom.go                 164 行（新增）  MT19937（_randommodule.c）
assets/rt/pyglob.go                   421 行（新增）  glob / fnmatch / os.symlink
assets/lib/glob.ae、fnmatch.ae          9 + 15 行（新增）
assets/lib/random.ae                  +99 行   Random 类（Lib/random.py）
assets/rt/str.go                     +19 −58 行  判定、strip、split / rsplit 改走 pyunicode.go
assets/rt/file.go                     +20 行   ReadText 的 errors
assets/lib/prelude.ae / os.ae          +5 / +3 行  isdecimal、lower → PyLower；read_text 的 errors、symlink
tests/run/33_pyunicode … 36_read_text_errors   4 个 golden 用例（.out 由 CPython 3.12 生成）
```

P13（cli/models）的改动。`deepinfer/` 一个字节未改：

```
cli/models.ae                                418 行（新增）  cli/models.py 的 Aether 版（Transport / set_printer 两个注入点）
test_cli_models.ae                           219 行（新增）  478 条断言
expected_cli_models.json                     67105 B（新增，oracle 生成，sha256 a6dce517f1c2ffac…）
oracle_cli_models.py                         346 行（新增）  exec 原版，网络换成离线桩；158 个用例都是数据
mutation_check_cli_models.py                 266 行（新增）  26 条变异
pypath.ae                              80 →  94 行（+14）   stem；join 的根 / 绝对 name / 空 base；name(".") == ""
oracle_model_probe.py                 512 → 520 行（+8）    join / parts 两段基准
test_model_probe.ae                   255 → 268 行（+13）   2022 → 2078 条
mutation_check_model_probe.py         336 → 349 行（+13）   28 → 30 条；3 条 pypath 变异按新段重推
```

`~/aether`（P13 部分，仍未提交）：`assets/rt/pyglob.go` +6 行（`IsLink`）、`assets/lib/os/path.ae` +2 行（`islink`）。

> `apps/paged_scheduler.py` 在 P6 / P7 / P8 三轮里**都是一字未动**（1381 行 / 57393 B / 纯
> CRLF）——这是「数据面零改动」这句话的硬证据，也是换行表错误的对照物（本轮改动的五个
> Python 文件全是纯 LF）。

> 探测脚本的取舍口径：**结论已被正文引用的留在模块目录原位**（`moe/_probe_lang.ae`、
> `moe/_probe_pool*.ae`），其余一次性探针全部收进 `_archive/probes-dev/`（现 39 个，
> 含本轮清掉的 `_probe_env*.ae` 与 `_probe_p21~p29.ae`）。它们全部是 `print` 型探针，
> 不产出断言，不进 `run_tests.sh`（脚本按 `test_*.ae` 匹配），删留都不影响回归数字。
> 变异脚本**旧口径「跑完即删」**：`moe/_mutate_pool.py` 与 `_mutate_model_spec.py` 均已
> 删除，只留本文的矩阵作为记录。
> **P8 起改为常驻**：`specdecode/mutation_check_draft_policy.py` 与
> `tests/engine/mutation_check_spec_sample.py` 都留在原位。理由是它们修的是「改错不报错」
> 的那类语义（分布偏移、接受率虚高），矩阵本身不足以复核——必须能随时复跑。代价是这类
> 脚本会写源文件，所以必须自带备份 / 哨兵 / sha256 自校验（见 §二 P8 坑位第 3 条）。

> `test_qwen2_config.ae` 必须放在 `aether/` 根目录而不是 `hugging_face/` 里：
> 模块搜索路径是「被 import 文件所在目录 → 主文件所在目录」，入口脚本放子包里
> 会让 `hugging_face.qwen2_config` 和它内部的 `import model_spec` 双双解析失败。

统一验证方式（每个模块目录下）：

```bash
export AETHER_LIB=E:/Aether/assets/lib
cd aether/moe && /e/Aether/bin/aether.exe run test_memory_backend.ae
cd aether/moe && /e/Aether/bin/aether.exe run test_olmoe_spec.ae
cd aether/moe && /e/Aether/bin/aether.exe run test_gguf_split.ae
cd aether/moe && /e/Aether/bin/aether.exe run test_expert_worker_pool.ae
cd aether && /e/Aether/bin/aether.exe run test_environ.ae
cd aether && /e/Aether/bin/aether.exe run test_model_spec.ae
cd aether && /e/Aether/bin/aether.exe run test_qwen2_config.ae
cd aether && /e/Aether/bin/aether.exe run _smoke_model_spec.ae
```

Python 基准生成（改写实现后重跑即可对齐）：

```bash
C:/Users/13567/.workbuddy/binaries/python/versions/3.13.12/python.exe aether/moe/oracle_memory_backend.py
C:/Users/13567/.workbuddy/binaries/python/versions/3.13.12/python.exe aether/moe/oracle_olmoe_spec.py
C:/Users/13567/.workbuddy/binaries/python/versions/3.13.12/python.exe aether/moe/oracle_gguf_split.py
C:/Users/13567/.workbuddy/binaries/python/versions/3.13.12/python.exe aether/moe/oracle_expert_worker_pool.py
C:/Users/13567/.workbuddy/binaries/python/versions/3.13.12/python.exe aether/oracle_environ.py
C:/Users/13567/.workbuddy/binaries/python/versions/3.13.12/python.exe aether/oracle_model_spec.py
C:/Users/13567/.workbuddy/binaries/python/versions/3.13.12/python.exe aether/oracle_qwen2_config.py
```

`oracle_environ.py` 用 `exec(源码)` 直接执行 `deepinfer/environ.py`，绕开包
`__init__.py` 里的 `import torch`——本机没有 torch，这是能拿到基准的前提。
同法适用于任何「模块本身干净、但被包 `__init__` 拖进 torch」的文件。

`oracle_model_spec.py` 更进一步：它在 `sys.modules` 里先装三个桩（`torch` 只留
三个 dtype 对象、`typing_extensions.Self`、真身 `attrdict`），再 exec
`deepinfer/model_spec.py`。这样基准值来自**原版那一行代码**，而不是我照抄一遍。
`oracle_qwen2_config.py` 复用它的桩，只额外把原版 `qwen2_config.py` 也 exec 进来
——包括那行 `Path` 与 f-string，所以连 `got {...!r}` 的引号形态都是从原文跑的。

---

## 五、《单用户 300 TPS 融合方案》差距分析（P11 之后；只做分析，未实现）

输入：`docs/300tps-融合方案.md`（278 行）。方案 §9 的分工是「Aether 写控制面：α 在线估计、k 自适应、
域分类、n-gram 索引、冷却状态机；反量化 kernel、MLA 算子、all-to-all 打包留 CUDA」。下面逐条对到
`aether/` 里已经逐字节对齐的模块，分三档：**能直接用现有模块落地 / 需要补库或补规格 / 超出可达边界**。

### 5.1 §9 列出的五件控制面

| §9 条目 | 方案出处 | 现有 Aether 模块 | 判定 | 缺口 |
|---|---|---|---|---|
| α 在线估计 | §4.5.5-1 | `specdecode/draft_policy.ae`：`DraftPolicy.record` / `alpha_of`，按 (档位, 域, 位置桶) 记 `accepts/trials`、EWMA 0.8 + Laplace、逐位 trial（不池化） | **直接可用** | 无。P5 169 条 + P10 用新输入重探上游时修掉两处（`t_base`、同频决胜），与 Python 生产版 `draft_policy.py` 逐位一致 |
| k 自适应 | §4.5.2、§4.5.5-2 | `draft_policy.ae`：`tau_of` / `p_step_ms` / `tps` / `best_k` / `k_for`（8% 迟滞、`T_base` EWMA）；`specdecode/spec_decode.ae`：`plan_k` / `plan_batch_km1`（batch 取最保守的 k） | **算法直接可用；常量要补参数** | `VERIFY_GROWTH=0.06`、`DRAFT_STEP_MS=0.07` 是**模块常量**，`tps` / `best_k` 只透传 `t_base`。这两个数是按 8×L40、1B-Q4 草稿标定的，换硬件（见 5.4 的 A2）就错。要做成参数并在线标定。原版也是常量：按 §8 先改 Python 正源、再用 oracle 重生成基准、再移植，不能只改 Aether |
| 域分类 | §4.5.5-3（域上限）、§4.5.6 | `draft_policy.ae`：`Domain` / `DOMAIN_CAP` / `select_tier`；`spec_decode.ae`：`resolve_tier` | **部分** | 有「域 → 档位 / k 上限」的映射，**没有分类器**（请求 → MATH / GENERAL / CODE）。P6 的 `_submit_request` 负责写 `request.domain`，但 `apps/spec_paged_scheduler.py` 不在本机；方案本身也没给分类算法。属纯控制面、可达，但按 P5 先例要先写可执行规格（oracle）再移植 |
| n-gram 索引 | §4.5.4 | `draft_policy.ae`：`NgramIndex`；`spec_decode.ae`：`NgramProposer` | **直接可用** | 无 |
| 冷却状态机 | §4.5.5-3 | `draft_policy.ae`：`in_cooldown` / `advance`（连续 3 步 < `MIN_ALPHA=0.35` → 冷却 32 步） | **直接可用；阈值要重标** | `MIN_ALPHA` 同样是按方案的成本模型定的；A2 上 MTP-1 的盈亏点是 α≈0.18（见 5.4），0.35 会在 MTP 仍有 +15% 收益时把它关掉 |

### 5.2 方案里其余属于控制面、但 §9 没点名的

| 条目 | 方案出处 | 现有模块 | 判定 | 缺口 |
|---|---|---|---|---|
| ECS 热度更新移出 CUDA Graph 捕获区，改按请求批量结算 | §4-2 | `ecs/controller.ae`：`observe_routes(layer, expert_ids, counts)` 本来就是「一层一批」接口 | **可用 + 小补** | 缺「decode 期间按请求累计、请求结束一次性结算」的聚合器（几十行）。无原版，要先写规格 |
| 专家亲和绑定（统计共现，把常一起激活的专家放同卡） | §5 | `ecs/transport.ae`（专家放置、热复制、负载打分）、`moe/layout.ae` | **部分** | 放置与打分已有；共现统计与聚类无原版、需新写。属控制面、可达。没有 8 卡就无从验收收益 |
| 推测解码控制面原语 | §4.5.6 | `spec_decode.ae`：`match_prefix` / `plan_k` / `resolve_tier` / `ProposerSet` / `accepted_and_bonus` | **直接可用** | 无（P10，5749 条） |
| 拒绝采样（温度 > 0 也无损） | §3.2-2、§4.5.4 | 无。Python 正源 `deepinfer/engine/spec_sample.py`（P7 / P8）**不在本机**，只在 Windows 工作树 | **需补库 + 需拷源文件** | ① 源文件要像 P10 那样由用户拷来。② 接受判定（`p(d)` / `min(1, p/q)`）是标量算术、可移植，但 `filtered_probs`（logits → p）与纠正 token 的重采要整条 248320 维分布，属数据面。③ 可复现的种子 RNG：Aether 的 `random` 走 Go 运行时，不是 MT19937，要与 Python `random.Random` 逐位一致需补 MT19937 + `random()` 的 53 位拼法；`TorchRng` 与 torch 随机流逐位一致不可达 |
| 验收指标（per-step host 时间、TPOT 抖动） | §4 验收 | `engine/metrics.ae` | **形态可用** | 数据要由数据面上报 |
| 混合精度矩阵 | §2.1 | `quantization/formats.ae`、`moe/gguf_table.ae`（24 种量化逐位一致） | **只有策略表能做** | 「哪个组件用哪种精度」是配置，可描述；FP8 / Q4 的计算内核不可达 |

### 5.3 超出可达边界（与 §三 的分界一致）

§2.2 融合反量化 GEMV/GEMM、MLA / FP8 注意力算子、§4-1 decode 的 CUDA Graph 化、§4-3 消除 `.item()`
同步、§5 的 all-to-all 打包与 PCIe 通信、DSpark 的半自回归草稿与置信度头（要训练好的权重和 GPU 前向）、
torch RNG 流的逐位复现。全是数据面，Aether 当前没有对应的 GPU 能力，方案 §9 也明确不让 Aether 写。

**真正的落地缺口不在算法，而在「桥」**：上表里「直接可用」的模块，现在只是与 Python 正源逐字节对齐的
孪生实现，**没有任何运行时调用它们**。生产路径仍是 Python 正源（P6 的设计：`deepinfer/engine/` 两个模块
是唯一正源）。要让 Aether 版真正进生产，需要一条边界，三选一：

1. **Aether → Go c-shared 库，Python 用 ctypes 调**：Aether 现在按 `CGO_ENABLED=0` 构建，没有导出 C ABI 的
   机制，需要补工具链（可达，工作量中等）；
2. **旁路进程 + stdio / HTTP 的 JSON 行协议**：Aether 已有 `http`、通道与协程。每步一次往返，估计
   0.05–0.2 ms（未测）：对 A2 35 ms 的步长不到 1%，对方案 4.5 ms 的步长是 1–4%；
3. **维持现状**：Python 正源上生产，Aether 只做对拍。

另外，方案 §4.5.6 的接入点写的是 `apps/paged_scheduler.py`，而 A2 上实际在跑的是
`deepinfer/qwen35/fast.py`（单请求 + CUDA Graph），接口不同，见下一节。

### 5.4 A2 单卡现实目标（实测，2026-11-27）

方案按 **8× L40 / 384 GB / 6.9 TB/s** 写，552B（16B 激活）的 V4.1-Flash 在它上面才谈 300 TPS。A2 是
**单卡 15 GB / 200 GB/s**，单算显存就放不下 552B（Q4 也要约 276 GB），**物理上不可能**。能冲的是 4B / 9B-Q4
小模型的单用户 decode。下面全是 `~/a2ctl/a2` 实测的数（只读、每次 1–3 min）。没改 `qwenjev` 服务、没换它的
模型，也没动时钟（沿用机器上已有的 `thermal-governor.timer`）。

**硬件与现场**

| 量 | 值 | 出处 |
|---|---|---|
| GPU | NVIDIA A2，15356 MiB，GDDR6 128-bit @ 6251 MHz（理论 200 GB/s），60 W，被动散热 | `nvidia-smi` |
| SM 时钟 | **被限在 ≤ 1000 MHz**（上限 1770）：`thermal-governor.timer` 每 10 s 按温度设 1000 / 700 / 500 MHz 天花板；实测全程 997 MHz、53–59 °C | `nvidia-smi` + `/opt/llama/thermal-governor.sh` |
| 常驻进程 | `qwenjev` 占 4210 MiB（**unit 描述是 Qwen3-1.7B int8 + LoRA，由 Aether 构建的服务**，`POST /v1/systemone` @ :8460），ComfyUI 54 MiB；空闲 10686 MiB | `systemctl cat qwenjev`（只读） |
| 实测带宽（torch） | 纯读 **175 GB/s**、拷贝 167.5 GB/s、torch fp16 GEMV 113.8 GB/s | `/root/di_work/probe_bw.py` |

**decode 实测**

| 引擎 / 模型 | 显存 | plain decode | MTP-1 推测 | 带宽利用 |
|---|---|---|---|---|
| DeepInfer `qwen35/fast.py` · Nyx-RP-9B Q4_K_M | 权重 5.93 GiB + 草稿头 487 MiB（248320 行里的 151904 行），ctx 4096 fp16 KV；加载后空闲 3654 MiB | **28.3–29.2 tok/s**；步长 35.2 ms @pos16、36.3 ms @pos2048 | 4 条提示 **45.36 / 35.24 / 35.08 / 48.23 tok/s**（接受率 0.88 / 0.46 / 0.41 / 0.94，均值 41.0）；步长 41.4 ms（+17.6%）；**4 条全部 `MTP == plain: True`** | 按 5.93 GiB 全读计 181 GB/s；扣掉只按行取的 token embedding 约 165 GB/s。即 torch 纯读的 94–103%，**已贴带宽墙** |
| DeepInfer `fast.py` · Qwen3.5-4B Q4_K_M | — | **跑不了**：`_check_config` 拒收 `hidden_size=2560`（只收 1024 的倍数、≤ 8192） | — | — |
| llama.cpp b12170 `llama-bench` tg64 · Qwen3.5-4B Q4_K_M（2.54 GiB） | — | **24.71 ± 0.01 tok/s** | — | 67 GB/s（**34%**：不是带宽瓶颈，是 1 GHz 下的 kernel 粒度 / 启动开销） |
| llama.cpp tg64 · Nyx-RP-9B Q4_K_M（5.37 GiB） | — | 16.65 ± 0.01 tok/s | — | 96 GB/s（48%） |

MTP 的吞吐与 `TPS = (1+α) / 41.4 ms` 对得上（α=0.88 → 45.4、0.46 → 35.3，实测 45.36 / 35.24）。把多出的
6.2 ms 拆开（**推算**，不是直接测量）：草稿头 0.51 GB ÷ 181 GB/s ≈ 2.8 ms，MTP 那一层约为主干的 1/32 ≈ 1.1 ms，
剩下约 2.3 ms 是多验 1 个 token 的增长，`g ≈ 2.3 / 35.2 ≈ 0.065`。这与方案 §4.5.2 的 `growth = 0.06` 吻合，
差别全在草稿成本 `c`：A2 上 MTP-1 的 `c ≈ 3.9 ms`，方案写的是 0.07 ms。

**瓶颈**：9B 走 DeepInfer 时**纯粹是显存带宽**（读一遍权重 ≈ 一步，已到实测纯读带宽的 94–103%）。1 GHz 的
SM 天花板不影响 plain decode（显存时钟在满速 6251 MHz），只影响算力型的部分（prefill 这次 78–118 tok/s；
k 大时的多 token 验证可能转入算力瓶颈，未测）。4B 的瓶颈在**还没上快路径**：llama.cpp 只用到 34% 带宽。

**A2 上小模型冲 300 TPS 可行吗、差多少**

`TPS = τ / T_step`，`T_step` 的下限是「读一遍权重」。

| 目标 | `T_step` 下限 | 300 TPS 要的 τ | 现实 τ 上限 | 结论 | 差距 |
|---|---|---|---|---|---|
| 9B（6.37 GB 全读 / 实测纯读 175 GB/s） | 33–36 ms | **≥ 10** | MTP-1 的 τ ≤ 2 → 理论 ≤ 48 tok/s（实测最好 48.23） | **不可行**（物理） | 实测均值 41 tok/s → **7.3×**；plain 28.4 → 10.6× |
| 4B（快路径估算约 2.8 GiB，读量约 2.6–3.0 GB） | 约 15–17 ms → plain 上限约 60–67 tok/s | **≥ 4.5–5** | MTP-1：`(1+α)/(17.7+2.2 ms)` → α=0.7 约 85、α=0.9 约 95 tok/s。n-gram（c=0、g=0.065）：k=8 要 α≥0.96，k=10 要 α≥0.95 才过 300 | **一般对话不可行**；只有逐字复制型负载（代码编辑、RAG 引用原文、JSON 模板）能摸到 300 的边 | 今天 24.7（llama.cpp）→ **12×**；上快路径后 plain 约 60 → 5×；再加 MTP 约 85–95 → 3.2–3.5× |

> 4B 那一行是**估算**：快路径不收它的形状，没法实测。估算口径：9B 在快路径上的显存占用与 GGUF 之比
> （5.93 / 5.37）套到 4B 上，再按实测 175 GB/s、90–95% 利用率算；草稿头按 151904 × 2560 行缩放。

**方案 §4.5 哪几条在 A2 上能用**

| § | 条目 | A2 上 | 说明 |
|---|---|---|---|
| 4.5.1 | 草稿成本表 | **数不能搬** | 带宽是方案的 1/34.5。1B-Q4 草稿每 token 0.5 GB ÷ 181 GB/s ≈ 2.8 ms，是 4B target 一步的约 17%（方案里是 1.5%）。**实测（第八章）**：0.35 GB 的 530M-Q4_0 草稿每 token 6.26 ms，是 OLMoE 一步的 51%，远高于按带宽折算的约 2 ms——A2 上 batch 1 的小模型成本跟层数走，不跟字节走 |
| 4.5.2 | k\* 由 α 决定 | **公式能用，常量要重标** | `T_base`：9B 35.2 ms、4B 约 17 ms（估）；`g ≈ 0.065`（推算，与方案一致）；`c`：n-gram 0、MTP-1 约 3.9 ms（推算）、1B-Q4 约 2.8 ms/token。MTP-1 的 k 固定为 1，只剩开 / 关。`g` 只对 dense 成立：MoE（OLMoE）实测 0.28/token，由 k+1 个 token 的专家并集决定（第八章） |
| 4.5.3 | 4B 当草稿值不值 | **不适用** | A2 上 4B 是 target。4B 给 9B 当草稿：每 token 约 15 ms，k=4 就 60 ms，超过 9B 一整步；半自回归要 DSpark 训练过的头 |
| 4.5.4 | 三级串联 | **n-gram ✓、MTP-1 ✓、1B ✗** | n-gram 是唯一免费的档，在 A2 上价值最大。MTP-1 已在 `fast.py` 里，实测 +21% ~ +66%，是事实上的草稿档。1B 档：成本占比高，且需要同 tokenizer（Qwen3.5 词表 248320）的小模型，A2 上没有 |
| 4.5.5 | 门控三件事 | **α 在线 ✓；k 自适应 ✓（n-gram 档）；冷却 ✓ 但阈值重标** | MTP-1 盈亏点：`(1+α)/41.4 ≥ 1/35.2` → **α ≥ 0.176**。α=0.35 时 MTP 仍有 32.6 vs 28.4 tok/s（+15%），所以 `MIN_ALPHA=0.35` 在 A2 上太保守。n-gram 档 c=0，k=1 的盈亏点只有 α≥0.065 |
| 4.5.6 | 接入 ECS 的三个点 | **接口不同** | A2 跑的是 `fast.py` 单请求路径，不是 `paged_scheduler`。对应的点是 `generate(..., speculative=)`、`can_spec`（L581）这道闸、`last_accept_rate` 这条回填 |
| 4.5.7 | 三个前置条件 | **✓** | MTP 与 n-gram 都用 target 自己的 tokenizer；量化草稿与漂移兜底照用 |
| 4.5.8 | 300 TPS 结论 | **✗** | 9B 物理上不可能。4B 只在逐字复制型负载上可能 |

**建议的 A2 路线**（按 ROI 排，均未实施）：
① 让 `fast.py` 收 `hidden_size=2560`，4B plain 预计从 24.7 到约 60 tok/s，最大单项收益（**已做，实测 49 tok/s，见第七章**）；
② 把方案里的常量换成 A2 实测（`T_base`、`c`、`MIN_ALPHA≈0.18`），给 MTP-1 加上 §4.5.5 的在线 α 与冷却；
③ 加 n-gram 档（零成本），只在复制型负载上开大 k；
④ 显存感知门控：显存不够时干净地关掉 MTP，而不是半开（**已实现并实测，见第六章**）。
做完 ①–③，4B 的现实目标是 **85–120 tok/s**（一般对话）；300 只在复制型负载上可能。

---

## 六、A2 显存感知投机解码门控（实现 + 实测，2026-11-27）

任务：在 A2 的 `/root/di_work/src/deepinfer/qwen35/fast.py` 里加显式开关，显存不足时**完全关闭** MTP 投机解码
（不是半开），显存够才加载并启用；开 / 关两条路径输出必须逐字一致。约束照办：没碰 `qwenjev` 服务定义与它的
模型（全程 `active`，每次跑完显存回到它自己的 4278 MiB），没动时钟，每次实测 1–2 min。

### 6.1 改动文件

A2 的源码树**不是 git 仓库**，回滚点只有下面两份备份：

| A2 文件 | 改前 md5 | 改后 md5 | 行数 | 备份（回滚点） |
|---|---|---|---|---|
| `deepinfer/qwen35/fast.py` | `d5873c12…` | `4df6c8cf…` | 899 → 1002 | `fast.py.orig-20261127-gate` |
| `deepinfer/qwen35/ops.py` | `2ecb3307…` | `b0409de7…` | 1010 → 1016 | `ops.py.orig-20261127-gate` |

另在 A2 上新增对拍脚本 `/root/di_work/gate_check.py` 与结果 `/root/di_work/gate_runs/*.json`。本机留档在
`aether/a2_gate/`：两份 diff（`fast_gate.diff` 293 行、`ops_rng.diff` 44 行）、`gate_check.py`、`gate_compare.py`、
6 份结果 JSON。回滚：`cd /root/di_work/src/deepinfer/qwen35 && cp -p fast.py.orig-20261127-gate fast.py && cp -p ops.py.orig-20261127-gate ops.py`。

### 6.2 门控（`fast.py`）

**原来的半截门控错在哪**：`_matrix_names` / `_arena_bytes` 把 MTP 块（`blk.{n_layers}.*`）算进唯一的权重 arena，
`_plan_memory` 把它的 KV 层也算进计划。所以 MTP 的权重和 KV 在任何检查之前就已经分配好了，显存紧时还可能把主干
挤去 host embedding / int8 KV。`_load_draft_head` 的那道检查只决定「草稿头用子集还是整个 LM head」，MTP 照开，而且
退回的是更贵的那种：每步读 248320 行整头去做草稿。

**新开关** `enable_draft: bool | str = "auto"`（另有 `draft_margin`，缺省 `DRAFT_MARGIN = 256 MiB`）：

* `"auto"`（缺省）：主干**不含 MTP 块**做计划、建 arena、加载、`_alloc()`；然后 `_gate_draft()` 实测
  `torch.cuda.mem_get_info`，按
  `need = MTP 权重 + MTP KV + 草稿头 + 步内 scratch + max(VRAM_RESERVE + margin, 草稿头第二份)` 判定：
  * MTP 权重：`blk.N` 各矩阵的 `QTensor.alloc_bytes` 之和（与 arena 的取法逐字节相同）+ 7 个 f32 向量；
  * KV：`(max_ctx + 8) × KVCache.bytes_per_row`；草稿头：`head.nbytes × n / vocab`；scratch：`_alloc_mtp` 的缓冲 + 4 MiB；
  * 最后一项取 max：草稿头加载时会**短暂存在两份**（GGUF 原始行 + `from_raw` 重排出的新张量），剩余空间要能放下它。
  
  够：MTP 块装进**自己的 arena**、分配它的 KV，之后草稿头与 `_alloc_mtp` 照旧走。不够：`self.mtp = None`，
  `has_mtp`（原 L581 的判据）为假，`generate()` 走普通 decode。
* `True`：原来的行为（块在主干计划里、先装；草稿头的半截检查保留），供显式要求。
* `False`：根本不装 MTP 块。
* 判定过程写进 `self.draft_gate`（模式 / 是否启用 / 空闲 / 需要 / 各项明细 / 原因）并打日志。

**主干的内存计划不再看 MTP 块**（`"auto"` 与 `False` 都是），所以 MTP 开或关不会改变主干用 fp16 还是 int8 KV、
embedding 放卡上还是 host——这是「开 / 关输出逐字一致」在**贪心**下的结构性保证。重构只是把原代码挪位：
`_load_mtp_block`、`_draft_ids`（从 `_load_draft_head` 原样抽出）、`_q(..., arena)`、`_names_bytes`、
`_has_mtp_block`、`_mtp_matrix_names`；`_plan_memory` / `_matrix_names` / `_arena_bytes` / `_load` 加 `mtp=` 参数，
缺省 `True` 即旧行为。

### 6.3 顺带修掉：采样时开 / 关不一致（`ops.py` 三个 kernel + `fast.py` prefill 一行）

首轮对拍：贪心 4/4 一致，**带种子采样 0/4**。用未改动的原版（两份 `.orig` 拷进独立目录单跑）复测，同样 0/4，
所以是原有行为，不是门控引入的。原因在采样 kernel `topk_stage2`：随机数取
`u = splitmix64(seed ^ ctl[2]·C ^ row)`，`ctl[2]` 每次**调用**加 1。普通路径一个 token 调一次，MTP 一步调一次、
采 2 行，于是第 n 个 token 在两条路径上拿到的 `u` 不同。两条路径各自都是正确的采样器，但门控会让**同一个带种子
的请求按加载时的剩余显存给出不同文本**，这正是本任务要求排除的。

修法：第 `t` 行用计数 `ctl[2] + t`；计数按**实际产出的 token 数**前进：`advance_ctl` 加 `T`、`mtp_verify` 加
`1 + acc`、prefill 采样后加 1（主机侧一次张量运算，按流顺序排在采样之后）。kernel 内的自增删掉——T=2 时它本来
还是个潜在竞争：块 1 自增时块 0 可能还没读。第 0 行的 key 与原来逐位相同（`seed ^ ctr·C`），普通路径每 token
仍加 1，所以**普通采样的文本与原版逐位相同**（实测 8/8）。无损的理由：MTP 的接受判据是「采到的 y0 == 草稿」，
接受时第 1 行正是在 y0 已入上下文的条件下算的，与普通路径同一位置的条件分布、同一个 `u` 完全一样。

### 6.4 验证（A2 实测：Nyx-RP-9B Q4_K_M、ctx 4096、4 条提示 × {贪心, seed=1234 采样} × 32 token）

每个阶段一个进程，同一请求各跑 `speculative=False` / `True`，`gate_compare.py` 按整数 token 列表逐个比：

| 阶段 | 代码 | MTP | 加载后空闲 | 门控原因 | 普通 == 原版普通 | 投机 == 普通（贪心 / 采样） |
|---|---|---|---|---|---|---|
| `orig` | 未改动的原版 | 开 | 3654 MiB | —（原版无门控） | 8/8 | 4/4 / **0/4** |
| `auto_before_rngfix` | 门控，旧采样 kernel | 开 | 3652 MiB | 需要 1312、空闲 4794 | 8/8 | 4/4 / **0/4** |
| `auto` | 门控 + 采样修正 | 开 | 3652 MiB | 需要 1312、空闲 4794 | 8/8 | 4/4 / **4/4** |
| `off` | `enable_draft=False` | 关 | 4794 MiB | `enable_draft=False` | 8/8 | 4/4 / 4/4 |
| `on` | `enable_draft=True` | 开 | 3654 MiB | `enable_draft=True` | 8/8 | 4/4 / 4/4 |
| `auto_hog` | `"auto"` + 先占 3600 MiB（**真实**显存不足） | **关** | 1194 MiB | 需要 1312、空闲 1194 | 8/8 | 4/4 / 4/4 |

* 门控明细（实测）：MTP 权重 147 + KV 16 + 草稿头 487 + scratch 6 + max(400 + 256, 487) = **1312 MiB**。
* 合计比对 **2782 个 token，判定 PASS**；另外三个开 MTP 的阶段，贪心投机输出与原版的投机输出也逐个相同（4/4）。
* 速度无回退：所有阶段普通 decode 28.3–29.3 tok/s（步长 35.2 ms），MTP 35.1–48.3 tok/s（步长 41.4 ms），与原版相同。
* 显存：MTP 开时加载后空闲 3652 MiB（原版 3654）；关时 4794 MiB，即**还回 1142 MiB**；`auto_hog` 下主干照旧
  fp16 KV、embedding 在卡上（主干计划没被 MTP 影响）。
* A2 已有单测：`tests/qwen35/test_kernels.py` + `test_ops.py` **68 passed**。`test_server.py` 在收集阶段就报错：
  A2 上没有 `tests/qwen35/data/*.jinja`，是环境缺文件，与本改动无关。

### 6.5 留给后续的（已知、未动）

* 带种子的 **MTP** 采样文本与改前不同（现在等于普通路径）；普通路径的采样文本不变。
* 采样一致依赖「T=2 那一行的 logits 与 T=1 逐位相同」。这次 8 组 × 32 token 全部成立，但没有对所有形状证明
  （27B 没跑，A2 上它和 MTP 一起放不下，`auto` 应当会关掉 MTP——未实测，避免占卡）。
* `scripts/bench_qwen35_sampler.py` 反复调采样器、不推进 `ctl[2]`，现在每次拿同一个 `u`。只测耗时，不受影响。
* `server.py` 用的是缺省 `"auto"`：显存紧时 MTP 从「半开」变成「关」，这是本任务要的行为改变。
* 4B 仍上不了快路径（`hidden_size=2560`，见 5.4），门控对它无从谈起。

---

## 七、A2：快路径支持 Qwen3.5-4B，以及 MoE 实测（2026-11-27，A2 本地时间 11-28）

用户在 §五 的候选里选了「让 A2 快路径支持 4B（hidden 2560）」，并要求顺带测试 MoE。约束同前：动手前备份、
不碰 `qwenjev`、每次 GPU 占用都是短时的（单次 1–10 min，主要耗在加载）。

### 7.1 Qwen3.5-4B 上快路径

4B 被快路径拒收的原因不止 `hidden_size=2560`。逐项查出来是四件事：

| 障碍 | 原来 | 现在 |
|---|---|---|
| `hidden 2560` 不是 1024 的倍数 | `quant_a8` 一个 block 量化 1024 个值、grid `K/1024`；`_check_config` 拒收 | 末尾不满 1024 的 block 用 **warp 一致的守卫**跳过多余的 32-block、不写多余的超块记录；K 是 1024 倍数时代码路径与结果都不变。`_check_config` 改成 `% 256` |
| **Q5_K**（24 层线性注意力的 `attn_qkv` 与 `ssm_out`，共 48 个张量） | GEMV / dequant 只认 Q8_0 / Q4_K / Q6_K / IQ4_XS | 新布局 **Q5R** = Q4R 的三部分 + 每 lane 一个 32 位字放第五位：`(w << (4-g)) & 0x10101010`、`(w >> g) & 0x10101010` 直接落到每个字节的 bit 4。5 位值走有符号 dp4a，活化和公式与 Q4_K 相同。新增 `repack_q5r`、GEMV 的 `qt == 13` 分支、`deq_q5r_f16/f32` |
| `token_embd` 是 **Q6_K**，且与 LM head **共享**（GGUF 里没有 `output.weight`） | 只有 `embed_q4k`；head 写死读 `output.weight` | 新增 `embed_q6k`（与 ggml `dequantize_row_q6_K` 同一套算术）；`_head_name()` 在没有 `output.weight` 时取 `token_embd.weight`；按 qtype 选嵌入 kernel |
| 没有 MTP 块（`nextn 0`） | — | 门控自动判「GGUF 里没有 MTP 块」，走普通 decode |

改动文件（A2 源码树不是 git 仓库，回滚点是 `*.orig-20261127-4b`；本机留档 `aether/a2_gate/4b_moe/` 的三份 diff 与脚本）：

| 文件 | 改前 md5 | 改后 md5 | 行数 |
|---|---|---|---|
| `deepinfer/qwen35/kernels.py` | `70936afc…` | `7680e95c…` | 972 → 1113 |
| `deepinfer/qwen35/fast.py` | `4df6c8cf…`（第六章门控版） | `bb79b2ad…` | 1002 → 1011 |
| `tests/qwen35/test_kernels.py` | `42e5e98f…` | `54bf240f…` | 新增 Q5_K / `embed_q6k` / 非 1024 倍数宽度用例 |

**验证**：

* A2 单测 `test_kernels.py` + `test_ops.py`：**85 passed**（原 68）。新增的都对 gguf-py 的 `dequantize` 比：Q5_K 的
  repack + dequant（fp32 / fp16 / 行区间）、`embed_q6k`、`quant_a8` 在 k = 256 / 1280 / 2560、Q5_K 与 Q4_K / Q6_K / Q8_0
  混合的 GEMV（K = 2560，T 1–4 × RPL 1 / 2 / 4）。
* **9B 不受影响**：第六章的 `auto` 阶段原样重跑，普通 / 投机、贪心 / 采样共 8 组 token 与改前逐个相同；步长 34.8 ms、
  MTP 41.3 ms，与改前一致。
* **4B 与 llama.cpp 的贪心对拍**（`ref_compare.py`，临时 llama-server，跑完即停）：4 条提示 48/48、20/20、**29/48**、48/48。
  第三条在第 29 个 token 分叉，处于近平局：我们的 top-1 logit 15.6323，llama.cpp 选的那个 15.6291，**差 0.0031**；
  第三名 15.5646。两个实现的 int8 活化 dp4a 累加顺序不同，差这么点是正常的。

| Qwen3.5-4B Q4_K_M · A2（SM 锁 997 MHz） | decode | 说明 |
|---|---|---|
| llama.cpp b12170 | 24.3 tok/s | §五 的实测，这次 server 上也是 24.2–24.3 |
| DeepInfer 快路径（本轮之前） | 跑不了 | — |
| **DeepInfer 快路径（本轮）** | **48.2–49.2 tok/s**（步长 20.7 ms @pos16、21.8 ms @pos2048） | **2.0×**；加载 2.0 s；显存 3.07 GiB（含 0.49 GiB 的重复嵌入，见下） |

§五 把 4B 上快路径后的 plain 估成 60–67 tok/s，实测 49。每步读的权重约 2.77 GB（去掉只按行取的原始嵌入），
÷ 20.7 ms ≈ 134 GB/s，是实测纯读 175 GB/s 的 77%，低于 9B 的 94%：2560 宽的矩阵小，GEMV 喂不满。
4B 这个 GGUF **没有 MTP 头**，§4.5 里能用的就只剩 n-gram。

### 7.2 MoE 实测

**OLMoE-1B-7B-0924-Instruct Q4_K_M**（16 层，64 选 8；仓库里的 `deepinfer/moe/olmoe_*` 路径）：

| 模式 | decode | 说明 |
|---|---|---|
| eager | 23.5 tok/s | host 绑定（存档：步长 41.7 ms 里 host 39.7 ms） |
| graph（CUDA Graph） | 43.9 tok/s | |
| fused | **51.4 tok/s** | 与存档 `olmoe_a2_full.json` 一致 |
| llama.cpp b12170 | **68–79 tok/s** | 比我们快 1.3–1.5× |

* 三种模式的贪心输出**逐个相同**（3 条提示 × 33 token）。
* 与 llama.cpp 的自由贪心前缀只有 9/33、15/33、9/33。所以又做了 **teacher forcing**：把 llama.cpp 的整条序列喂进我们的
  eager 解码器，逐位比 argmax。99 个位置里只有 5 处不同，logit 差 0.016 / 0.039 / 0.18 / 0.078 / 0.125（logit 本身在 15–25）。
  第 0 条的第一个分叉是 llama.cpp「is **the** Euro」对我们「is **Euro**」，差 0.016。结论：数值上一致，自由贪心分叉是
  近平局被级联放大的。64 选 8 的路由对这种微差特别敏感，差一点就换专家。

**DeepSeek-Coder-V2-Lite-Instruct Q4_K_M**（10.4 GB；`/opt/diq/lc/src` 的 `deepinfer bench`，它正是经 `cli/models.resolve`
选模型，即 P13 移植的模块）：

| 引擎 / 放置 | pp64 | tg32 | 显存 |
|---|---|---|---|
| DeepInfer `DeepSeekV2LiteGGUFRuntime` | 1.80 tok/s | **2.26 tok/s** | 峰值 6737 MiB（自己约 2.5 GB） |
| llama.cpp，路由专家全放 CPU（`-ncmoe 99`） | 40.1 | 11.5 | — |
| llama.cpp，一半 MoE 层的专家上 GPU（`-ncmoe 13`） | **69.2** | **16.1** | — |

DeepInfer 这条路径在 A2 上慢 5–7×，原因是设计取向，不是 bug。它的设计目标是 **4 GB 的 RTX 3050 笔记本**（模块头注写明）：
路由专家留在 GGUF / 页缓存里，每个 token 只把路由选中的专家经 PCIe 拷上卡。一个 token 约 26 层 × 6 个专家 × 4.9 MB ≈ 0.76 GB。
A2 这块卡的 **PCIe 只有 Gen3 ×8**，光这一项上限就约 8 tok/s，再加主机侧拷贝，实测 2.26。这台 VM 的 CPU 只暴露
**SSE4.2**（无 AVX / AVX2 / FMA），CPU 算专家也不是出路——但 llama.cpp 靠 36 个 vCPU 多线程仍然比逐 token 搬专家快。
A2 上空闲的约 10 GB 显存这条路径没用上：「pin-all」常驻模式被运行时的 70% 显存闸挡住（`run_256k.sh` 头注里的
8.87 GiB 对 7.6 GiB）。

### 7.3 留给后续的（已知、未动）

* 4B：共享嵌入在显存里有两份（原始 Q6_K 行供嵌入取行 + 重排的 Q6R 供 LM head），可以改成从 Q6R 直接取行，省 0.49 GiB；
  K = 2560 的 GEMV 只到 77% 带宽。
* OLMoE：fused 19.45 ms/步，比 llama.cpp 慢 1.3–1.5×，没有拆开看是哪一段。
* DeepSeek-V2-Lite：A2 上应该让专家常驻显存（ECS 的热专家缓存，或放宽 70% 闸），而不是逐 token 走 PCIe Gen3。
  llama.cpp `-ncmoe 13` 的 16 tok/s 是这块卡的现实参照。

复现（A2 上；脚本在 `/root/di_work`，本机副本在 `aether/a2_gate/4b_moe/`）：

```bash
cd /root/di_work/src && PYTHONPATH=/root/di_work/src:/root/di_work/pylib /opt/diq/venv/bin/python -m pytest -q \
    tests/qwen35/test_kernels.py tests/qwen35/test_ops.py          # 85 passed
bash /root/di_work/parity4b.sh                                     # 4B：对拍 llama.cpp + 步长
python /root/di_work/margin4b.py                                   # 4B 分叉处的 logit 差
bash /root/di_work/olmoe_parity.sh && python /root/di_work/olmoe_margin.py   # OLMoE：三种模式 + teacher forcing
cd /opt/diq/lc/src && PYTHONPATH=/opt/diq/lc/pylibs:/opt/diq/lc/src python -m deepinfer.cli bench \
    -m /opt/diq/models/coder-v2-lite/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf --meta /opt/diq/meta/coder-v2-lite -p 64 -n 32 -r 1
```

---

## 八、A2：OLMoE-1B-7B（Q4）+ 0.5B 草稿 + 投机解码（τ≈1.4）实测（2026-11-27，A2 本地时间 11-28）

用户给的题目：OLMoE-1B-7B（Q4）+ 一个小 draft（0.5B，Q4 只要 0.25 GB）+ 投机解码，τ≈1.4。也就是把 300 TPS 方案 §6 的
「+L2 DSpark（τ=1.5）」那一行，在单卡 A2 上用真模型、真草稿量一遍。约束同前：不碰 `qwenjev`，每次占卡 1–5 min，跑完即停。
本章**没有改 Aether 代码、移植层或 `deepinfer/`**，回归基线仍是第十四轮。

**结论**：τ 不是问题。实测草稿的 τ 比假设的 1.4 高（k=1 时 1.70，k=4 时 2.67），问题在成本，有两处：

* A2 上 0.35 GB 的草稿每 token 6.26 ms，是 OLMoE 一步的 51%；
* MoE 验证 T 个 token，要读这 T 个 token 各自路由到的专家，k=1 就贵 18–37%。

结果是**所有配置都比不投机慢**。τ≈1.4（llama.cpp 的合成接受）实测 **40.5 tok/s，不投机 80.6，即 0.50×**；按草稿的真实 τ，
最好的是 k=1 的 51.8 tok/s（0.64×）。

### 8.1 草稿怎么选、怎么来的

* **选型**。方案 §4.5.7 第一条：tokenizer 必须同款。OLMoE-0924 用的是 OLMo 从 GPT-NeoX 派生的词表（50304 个，BOS = EOS = 50279，
  `pre = olmo`），Qwen 系的 0.5B 第一个 token 就对不上。
  * A2 上 huggingface.co 不通，hf-mirror.com 通。镜像上同词表、0.5B 级的只有 AllenAI 的 **DataDecide 530M**。
  * 选的是其中 `dclm-baseline-75p-dolma1.7-25p`（DCLM 75% + Dolma 1.7 25%），数据配比最接近 OLMoE-mix-0924。
  * `tok_compare.py`：id 0..50279 **没有一处不同**，merges 50009 条完全相同。
* **转换**。它是 AllenAI 旧的 `hf_olmo` 格式：`att_proj` 是 q/k/v 拼在一起，`ff_proj` 是 SwiGLU 的两半。llama.cpp 的转换器
  不认这个格式，A2 上也没有转换器。于是自写 `olmo_hf_to_gguf.py`，映射成 llama.cpp 的 `llama` 架构：
  * q/k 做 convert_hf_to_gguf.py 对 HF Llama 做的那个行置换（OLMo 的 RoPE 是 rotate-half）；
  * OLMo 的激活是 `x, gate = chunk(2); silu(gate) * x`，所以 `ff_proj` **前一半是 up、后一半是 gate**；
  * tokenizer 元数据从 OLMoE 的 GGUF 原样复制。
* **验证**（实测，不是读代码推断）：
  * `olmo_ref.py` 照 OLMo 自己的前向写了一个 fp32 torch 参考（用未置换的权重 + rotate-half）。它与 llama.cpp 跑转换后的
    F16 GGUF 贪心比对，3 条提示 × 24 token **全部相同**，途中最小的 top1−top2 差是 0.041 nats。
  * safetensors 的 sha256 与镜像的 LFS oid 一致。
* **量化**：`d_model = 1344` 不是 256 的倍数，K-quant 用不了，取 **Q4_0**。
  * 353 MiB（4.95 BPW），`output.weight` 回退了一级。
  * 「0.25 GB」是 0.5B × 4 bit 的估法，实物是 0.35 GB。
  * Q4_0 与参考只在近平局处分叉（0.041 / 0.325 nats）。
* **对照档**：方案 §4.5 的「1B-Q4 甜点档」，用 `hamishivi/OLMo-1B-0724-Instruct-hf` 的 Q4_K_M（mradermacher 转的 GGUF，753 MiB，
  sha256 与镜像一致），词表与 OLMoE 逐 id 相同。

**引擎**：llama.cpp b12170 的 `--spec-type draft-simple`，固定 k（`--spec-draft-n-min 0`、`--spec-draft-p-min 0`），贪心。
DeepInfer 的 OLMoE 路径没有投机解码：fused decoder 只走 T=1，prefill 只取最后一位的 argmax。它的验证成本在 8.2 单独量。

**提示**：6 条（chat / explain / code×2 / math / list），套 OLMoE 的聊天模板，各生成 128 token。

### 8.2 成本

| 每 token 解码（A2，SM 997 MHz） | 大小 | ms/token | 占 OLMoE 一步 |
|---|---|---|---|
| OLMoE-1B-7B Q4_K_M，llama.cpp（`llama-bench tg64`） | 4017 MiB（每 token 读 706 MiB） | **12.15** | 1 |
| OLMoE，DeepInfer fused | 同上 | 19.51 | — |
| 草稿 DataDecide-530M Q4_0 | 353 MiB | **6.26** | **0.51** |
| 草稿 DataDecide-530M F16 | 1140 MiB | 15.05 | 1.24 |
| 草稿 OLMo-1B-Instruct Q4_K_M | 753 MiB | 11.36 | 0.94 |

**草稿不是按字节付钱的**：

* 353 MiB ÷ 6.26 ms = 59 GB/s，只有实测纯读 175 GB/s 的 1/3；
* A2 只有 10 个 SM、锁 ≤1 GHz，batch 1 时一层层串行的小 GEMV 吃的是延迟；
* 530M 有 16 层，与 OLMoE 一样深，所以 1/11 的字节只换来 1/2 的时间；
* 方案 §4.5.1「1B Q4 = 0.07 ms」那张表是按带宽折算的，在 A2 上不成立。

验证 T 个 token 的一次前向。llama.cpp 用 `llama-bench pp T`；DeepInfer 用 `OLMoEFusedPrefill.run` 的图，短上下文，不含额外
T−1 个位置的 LM head。

| T | llama.cpp ms | ×一步 | DeepInfer ms | ×一步 | 每层不同专家数 | 均匀路由时 | 字节模型 ×一步 |
|---|---|---|---|---|---|---|---|
| 1 | 12.93 | 1.06 | 21.69 | 1.11 | 8.00 | 8.00 | 1.00 |
| 2 | 14.38 | 1.18 | 26.81 | 1.37 | 12.76 | 15.00 | 1.39 |
| 3 | 19.22 | 1.58 | 30.51 | 1.56 | 16.62 | 21.12 | 1.71 |
| 4 | 23.71 | 1.95 | 36.88 | 1.89 | 19.85 | 26.48 | 1.98 |
| 5 | 28.12 | 2.32 | 39.51 | 2.03 | 22.64 | 31.17 | 2.20 |
| 6 | 33.09 | 2.72 | 41.54 | 2.13 | 25.04 | 35.28 | 2.40 |
| 8 | 43.68 | 3.60 | 52.46 | 2.69 | 29.03 | 42.01 | 2.73 |

* **「每层不同专家数」怎么来的**：把 OLMoE 自己的贪心文本 teacher forcing 过 eager 路径，记录 `route_topk`，统计连续 T 个 token
  在同一层碰到的专家并集。
* **路由有局部性**，比均匀路由少 15–30%。但 2 个 token 仍要 1 个 token 的 1.59 倍专家，4 个要 2.48 倍。
* **字节模型**：按 GGUF 实算，OLMoE 每 token 读 706 MiB，其中 465 MiB（**66%**）是 8 个专家。所以「字节模型」=
  0.34 + 0.66 × 专家倍数，与 DeepInfer 实测在 T=2–8 上差 ≤10%。
* **与 dense 的差别**：dense 模型多验一个 token 几乎不多读权重（§五 对 9B 推算 `g≈0.065`）；MoE 每多一个 token，就要多读约
  0.6 个 token 的专家。llama.cpp 在 k=1..4 上平均 `g = 0.28`/token，方案用的是 0.06。

### 8.3 τ：比假设的好

用 teacher forcing 测：在 OLMoE 贪心文本的每个位置上，取草稿的 8 token 贪心提议。贪心验证下输出与草稿无关，所以这样得到的
是每个 k 的精确 τ。

| 草稿 | τ(k=1) | τ(2) | τ(3) | τ(4) | τ(6) | 逐位 α_j（j = 1..6） | 首 token 命中率：chat / explain / code / math / list |
|---|---|---|---|---|---|---|---|
| 530M Q4_0 | **1.705** | 2.183 | 2.427 | 2.674 | 2.942 | 0.70 0.71 0.76 0.76 0.73 0.72 | 0.65 / 0.56 / 0.76 / 0.79 / 0.69 |
| 1B-Instruct | 1.810 | 2.411 | 2.854 | 3.162 | 3.772 | 0.80 0.82 0.85 0.85 0.85 0.85 | 0.76 / 0.63 / 0.92 / 0.83 / 0.73 |

* 逐位 α 基本不随位置衰减。方案的逐位衰减模型 `τ = 1 + Σαⁱ`，用 α = 0.70 / 0.80 算出的 τ 与实测差 ≤7%，**方案里 τ 这一半是对的**。
* 每个领域只有 1–2 条提示，不要据此推广。

### 8.4 端到端（llama.cpp draft-simple，贪心）

| 草稿 | k | τ（server 实测） | tok/s | ×不投机 | 与不投机逐 token 相同 | 每轮 ms | 按 bench 成本应为 | 多出的 ms |
|---|---|---|---|---|---|---|---|---|
| 无 | 0 | 1 | **80.56** | 1.00 | 6/6 | 12.41 | — | — |
| 530M | 1 | 1.734 | 51.78 | **0.64** | 3/6 | 33.5 | 20.6 | 12.8 |
| 530M | 2 | 2.207 | 44.33 | 0.55 | 3/6 | 49.8 | 31.7 | 18.0 |
| 530M | 3 | 2.494 | 38.41 | 0.48 | 3/6 | 64.9 | 42.5 | 22.4 |
| 530M | 4 | 2.748 | 34.75 | 0.43 | 3/6 | 79.1 | 53.1 | 25.9 |
| 1B-Instruct | 1 | 1.829 | 45.49 | 0.56 | 3/6 | 40.2 | 25.7 | 14.5 |
| 1B-Instruct | 2 | 2.473 | 40.71 | 0.51 | 3/6 | 60.8 | 41.9 | 18.8 |
| 1B-Instruct | 3 | 3.008 | 37.28 | 0.46 | 3/6 | 80.7 | 57.8 | 22.9 |
| **530M，合成接受 τ=1.4** | **1** | 1.347 | **40.52** | **0.50** | （输出无效） | 33.3 | 20.6 | — |
| 530M，合成接受 τ=1.4 | 2 | 1.286 | 25.85 | 0.32 | （输出无效） | 49.7 | 31.7 | — |

* **题目那组参数就是「合成接受」两行**。
  * 用的是 llama.cpp 的 `--spec-synth-len 1.4`：仅供基准，强制每轮接受长度均值为 1.4。
  * 它要求有真的投机上下文（没有时报 `synthetic acceptance requires an initialized speculative decoding context`），所以草稿照跑，
    成本照付。
  * 用 n-gram 起上下文时，n-gram 在这些提示上一次也没出草稿，等于不投机（80.07 tok/s）。
  * k=1 每轮 33.3 ms，与真实接受时的 33.5 ms 相同：**每轮成本与草稿猜得准不准无关**。
* **每轮比 bench 成本多 13–26 ms，且随 k 增长**。这部分没有拆开测，可能来自 server 投机循环本身：两个模型各自建图、多 token
  batch 不走 CUDA Graph、逐位采样，这些都在只有 SSE4.2 的 VM CPU 上跑。**即使把它全去掉**，按 bench 成本算，530M 在 k=1 也只是
  持平（见 8.5）。
* **一致性**：投机后 6 条里只有 3 条与不投机的贪心文本逐 token 相同。
  * 5 处分叉，在两种草稿、各个 k 下位置都一样；
  * 在 OLMoE 自己的 top-2 上全是近平局：0.044 / 0.019 / 0.042 / 0.026 / 0.090 nats；
  * 所以是 llama.cpp 的批量验证与单 token 解码数值不一致（不是 batch-invariant），与草稿无关；
  * 按本项目「同一输入逐位一致」的口径，llama.cpp 的投机输出不算无损。对照：第六章 9B 的 MTP 路径做到了 `MTP == plain`。

### 8.5 盈亏线

要追平不投机所需的 τ，括号里是逐位衰减模型下对应的 α。「DeepInfer + 530M 级草稿成本」中，草稿成本借用 llama.cpp 的
6.26 ms，因为 DeepInfer 没有 dense 小模型运行时。

| 引擎 / 草稿 | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| llama.cpp + 530M（bench 成本，不计循环开销） | τ≥1.70（α≥0.70） | τ≥2.61（α≥0.86） | τ≥3.50（α≥0.91） | τ≥4.38（α≥0.93） |
| llama.cpp + 1B | τ≥2.12（**不可能**，k=1 上限是 2） | 不可能 | 不可能 | 不可能 |
| llama.cpp + 免费草稿（n-gram） | τ≥1.18（α≥0.18） | τ≥1.58（α≥0.41） | τ≥1.95（α≥0.53） | τ≥2.32（α≥0.60） |
| DeepInfer + 530M 级草稿成本 | τ≥1.69（α≥0.69） | τ≥2.21（α≥0.71） | τ≥2.85（α≥0.78） | τ≥3.31（α≥0.79） |
| DeepInfer + 免费草稿 | τ≥1.37（α≥0.37） | τ≥1.56（α≥0.40） | τ≥1.89（α≥0.51） | τ≥2.03（α≥0.53） |

按题目的前提（τ=1.4、k=1）和 bench 成本算：

| 配置 | tok/s | 不投机 |
|---|---|---|
| llama.cpp + 530M | 67.8 | 82.3 |
| llama.cpp + 免费草稿 | **97.4（+18%）** | 82.3 |
| DeepInfer + 免费草稿 | 52.2（+2%） | 51.3 |

530M 实测 α = 0.70，正好卡在 llama.cpp 和 DeepInfer 两条 k=1 的盈亏线上。

### 8.6 对方案与已移植控制面的含义

用 `deepinfer/engine/draft_policy.py` 原文件算 530M 这组（`spec_report.py` 按路径加载它，不改它）：

| k | 方案一步 ms（`p_step_ms`，g=0.06、c=0.07） | 实测每轮 ms | 方案预测 tok/s（`tps`，α=0.70） | 实测 tok/s |
|---|---|---|---|---|
| 1 | 12.95 | 33.5 | 131.3 | 51.8 |
| 2 | 13.75 | 49.8 | 159.3 | 44.3 |
| 3 | 14.54 | 64.9 | 174.1 | 38.4 |
| 4 | 15.34 | 79.1 | 180.6 | 34.7 |

1. **两个常量都偏差很大**。
   * `DRAFT_STEP_MS`：0.07 对实测 6.26 ms（×89）。
   * `VERIFY_GROWTH`：0.06 对 MoE 实测 0.28（×4.7），而且不是线性的，由专家并集决定。
   * §五 已指出这两个常量该做成参数、在线标定。这里补上 MoE 下的形状：`T_step(k) ≈ T_base × (dense 占比 + 专家占比 × U(k+1)/top_k)`，
     U 是 k+1 个 token 的专家并集。
   * 方案 §6「+L2 τ=1.5 → 333 TPS」那一行假设 g=0.06。目标若是 MoE（V4.1-Flash 就是），batch 1 下这一行要重算：专家越多，
     并集越接近线性增长（OLMoE 的 64 选 8 在 2 个 token 时已经是 1.6 倍）。
2. **策略缺一道「投机本身划不划算」的闸**。
   * `select_tier` 只看 `α ≥ MIN_ALPHA`（0.35）；`best_k` 在 cap ≥ 1 时至少返回 1。没有任何一处拿 `max_k tps(α,k)` 去跟不投机的
     `1000/T_base` 比。
   * 方案常量下投机几乎总是赚，所以方案没写这道闸。
   * 换成 A2 标定的常量（g=0.28、c=6.26 ms），最优是 k=1、77.9 tok/s，**低于不投机的 82.3**，而策略仍会选 DRAFT_1B、k≥1。
   * 这是方案层面的缺口。Python 正源（`draft_policy.py`）与 Aether 版（`specdecode/draft_policy.ae`）逐位一致，按 §8 不能只改一边：
     要加闸，得先改 Python 正源、用 oracle 重生成基准、再移植。**这需要用户决定**，本轮没动。
3. **A2 上能赚的方向**（由上面的实测推出，都未实现）：
   * 免费或近乎免费的草稿 + k=1（n-gram / lookup），τ ≥ 1.18 就赚；
   * 浅草稿：A2 上草稿成本跟层数走，不跟字节走；
   * MTP 式的自草稿：第六章 9B 的 MTP-1 头只有主干 1/32 的层数，实测 +21% ~ +66%。但 OLMoE-0924 的 GGUF 里没有 MTP 头。
4. 方案 §3.3 把数学场景的 τ 放在 1.0–1.2。这次唯一一道算术题，首 token 命中率是 0.79（530M）/ 0.83（1B），比 chat 还高：题目短、
   行文程式化。只有一条样本，不足以推翻方案，仅作记录。

### 8.7 文件

**A2**（不在 git 里）：

* 脚本在 `/root/di_work/spec/`，原始数据在 `runs/`：
  * `spec_run.py`：驱动 llama-server，子命令 target / greedy / tau / e2e / synth，每个子命令自己起停 server，跑完即停；
  * `olmo_hf_to_gguf.py`、`olmo_ref.py`、`compare_ref.py`、`di_verify_cost.py`、`spec_margin.py`；
  * `prep.sh`、`bench.sh`、`tau_e2e.sh`、`synth_margin.sh`。
* 下载与转换出的模型在 `/root/di_work/models/`，**没有放进 `/opt/diq/models/`**，合计约 4.75 GB，不需要时可整个目录删除：
  * `datadecide-530m/`：safetensors 2.39 GB + tokenizer / config；
  * `datadecide-530m-f16.gguf`：1.20 GB；
  * `datadecide-530m-q4_0.gguf`：0.37 GB；
  * `olmo-1b-instruct/OLMo-1B-0724-Instruct-hf.Q4_K_M.gguf`：0.79 GB。

**本机**：`aether/a2_gate/spec_olmoe/`。
* 上述脚本的副本，以及 `runs/` 里的全部原始 JSON / jsonl。
* `spec_report.py`：读 `runs/`，按路径加载 `deepinfer/engine/draft_policy.py`，打印本章所有表。运行：`python3 spec_report.py`。

复现（在 A2 上，总共约 15 min；GPU 分段占用，每段 ≤5 min）：

```bash
cd /root/di_work/spec
bash prep.sh          # sha256、OLMoE 贪心基准、转换 + Q4_0、fp32 参考对拍
bash bench.sh         # 1B 词表核对；llama-bench：OLMoE pp1..9 / tg64，三种草稿 tg64
bash tau_e2e.sh       # teacher forcing τ；端到端 k=0..4（530M）/ 1..3（1B）
bash synth_margin.sh  # 分叉处的 margin；合成接受 τ=1.4（n-gram 与 530M 两种上下文）
cd /root/di_work/src && PYTHONPATH=/root/di_work/src /opt/diq/venv/bin/python /root/di_work/spec/di_verify_cost.py
```

## 九、A2：10M（10,000,000 token）上下文（2026-11-28，A2 本地时间同日）

用户给的题目：在 A2 上实现 10M（10,000,000 token）上下文支持。

"上下文"沿用 `docs/LONG_CONTEXT_1M.md` 的定义，即全量召回：

* 每个 token 都由模型编码进 KV 库；
* 提问时用模型自己的注意力对库里**每一个**位置打分定位，再读回原文作答；
* 不是文本检索。A2 上那份 `hierarchical_service.py`（SQLite FTS5 + 短窗口）是另一回事。它依赖的
  `deepinfer.retrieval` 也不在 A2 的树里。

模型、方法、评测都与 4M 那次相同：

* 模型 DeepSeek-Coder-V2-Lite-Instruct Q4_K_M；latent fp8 KV；DCA（trained 128K、chunk 96K）；有界编码；
* 39 针 / 21 题，`needle_complex.answer_questions` 原样调用；
* 唯一的改动是编码窗口：96K → **16K**（理由见 9.2）。

本章没有改 Aether 代码、移植层，也没有改本地仓库的 `deepinfer/`，回归基线仍是第十四轮。
所有改动都在 A2 上的工作副本 `/root/di_work/lc10m/src`，它从 `/opt/diq/lc/src` 复制而来。

### 9.1 前一次尝试停在哪（`/opt/diq/run_10m.sh`、`run_256k.sh`，不是本会话做的）

那次给 `LatentKVCache` 加了第三层：一个 mmap 的文件（`mapped_empty`），页面走页缓存。

* **10M**：`run10m_3q.log` 只跑完第一个 16K 块（3.4 min）就停了。
  * 脚本注释的结论是 "~41 h before the first question is asked"。
  * 原因：专家 8.87 GiB 放不进显存（运行时 70% 门槛只给 7.6 GiB）。
  * 每个 16K 块都要从 45 MB/s 的盘重读 9.65 GiB 权重。
  * 165 GiB 的 mmap KV 文件把页缓存里的模型文件挤掉了。
* **256K 退一步验证三层**：prefill 到 196,608 时在 `merge_partials` OOM（`run256k_disk.log`）。

### 9.2 这台机器的约束（实测）

| 项 | 值 | 来源 |
|---|---|---|
| 显存 | 15,356 MiB；qwenjev 占 4,278；runtime（专家不常驻）加载后再占 2.16 GiB → **剩 8.16 GiB** | `bench2_262144.log` |
| 内存 | 19.5 GiB；qwenjev / ComfyUI 大半已换出到 swap（4 GiB swap 已用 2.9） | `free`、`/proc/*/status` |
| 盘 | O_DIRECT 顺序读 **34–80 MB/s**（dd 79.6、Python 34），写 **34 MB/s** | `disk_bench2.log` |
| 10M 的 KV | 17,712 B/token × 10,002,048 槽位 → **165 GiB**，只能放盘 | `bytes_per_token` |
| prefill（16K 块，窗口 16K） | **31 s/块** → 611 块 ≈ **5.3 h**；窗口 96K 时估计约 3 倍 | `stream_check_131072.log` |
| 定位 kernel | 默认 8 warps **2.4 TFLOPS**；4 warps **3.7 TFLOPS**，且逐位相同 | `locate_tune.log` |
| 专家搬运（页缓存命中） | `load_experts` 16 个专家 33–38 ms（2.5–2.8 GB/s）；decode 每 token ~0.3 s | `expert_bench.log` |

**结论：这台机器上 10M 的成本在盘和算力，不在容量。**

* 165 GiB 放得下：盘上剩 479 GB。
* 但每次全量定位要把 165 GiB 从盘读一遍，按 47 MB/s 要约 1 h。
* 带回答的定位（~300 token）在 10M 上每层 27.5 s 算力（9.6 实测）。

**编码窗口用 16K**（`LONG_CONTEXT_1M.md` §4.8）：

* 2M 上 16K 窗口两次分别 20/21、21/21；VT 的不稳与 96K 相当。
* 96K 窗口在 A2 上 prefill 估计要约 16 h（窗口里的注意力约 3 倍，未实测）。

### 9.3 设计（新文件，`deepinfer/` 下的原模块一行没改）

**`deepinfer/moe/latent_stream.py`**

* `StreamedLatentCache`：GPU 上只放 sink（64）和最近 64K 个槽位的环形缓冲（1.08 GiB）。
  * 有界编码 prefill 只读这两样，所以 prefill 从不碰盘上的旧数据（`disk_reads = 0`）。
  * 每个块写完就 `commit`：旁路 stream 拷到锁页缓冲，写线程用 O_DIRECT 写进每层一个文件。
  * 文件按 16K 槽位分块：`[latent fp8 | scale fp32 | pe fp16]`，每块 10.25 MiB，4 KiB 对齐。
  * 字节就是 `LatentKVCache` 会存的那些：同一个 `quantize_fp8_groups`。
  * 环里的槽位被覆盖前，先等它的拷贝事件（stream 之间不互相排序）。
* `LayerStage`：一层完整序列的一层 `LatentKVCache`，显存放得下多少放多少，其余放锁页内存。
  * 原封不动的 `latent_locate.locate_attention` 走它，与走常驻缓存看到同样的字节。
* `LayerPrefetcher`：用页缓存把下一层文件提前读进来，与这一层的计算重叠。
* `TokenArray`：int32 的 `slot_tokens`。10M 个 Python int 约 360 MB。
* `GpuYield`：qwenjev / ComfyUI 的 CPU 时间在动，就先排空自己的队列、停下来，等它们静 3 s 再继续。
* `HostBuffer`：按实际大小锁页、页对齐（O_DIRECT 需要）。

**`deepinfer/moe/streaming_longctx.py`**

* `StreamingLongContext(DeepSeekLongContext)`：prefill 一块一块调父类自己的 `_run`，块与运算都同原来。
* 每 8 块写一次 `state.json` + `tokens.bin`；`resume()` 从最后一个检查点接着跑。

**`deepinfer/moe/latent_batch.py`**

* `locate_many`：一组查询逐层走，每层只从盘上搬一次，所有查询都在这一层上跑完再进下一层。
  * 每个查询的运算与 `latent_reread.locate` 的融合路径完全相同。
  * 每层结束把各查询的状态存盘（几十 MB），一次跑几小时的 pass 可以断点续跑。
* `DiskStager`：每个 pass 按最大的查询定显存分配。
  * 显存先给块质量缓冲：`ceil(N/64) × 行数 × 4 B`，10M、280 token 时 2.8 GiB。
  * 再给 2 GiB 临时量，余下给这一层。
* `BatchedScorer`：每题一个线程，`needle_complex.answer_questions` 原样跑。
  * 它对长会话的 `score_blocks` 调用被挂到一个共享 pass 上：所有活着的题都在等定位时，才跑一个 pass。
  * 中性基线跟着第一个 pass 一起算（`LAZY`）。
  * 每个 pass 的结果按请求的哈希存盘，重跑时直接命中。

**`scripts/needle_10m.py`**：上面三者 + `answer_questions`；`--phase prefill|answer|all`，可停可续。

**专家**：既不放显存（放不下），也不在内存里另存一份。

* 第一次跑 `bench2` 用了 `expert_cache_mb=9400`，进程涨到 12.8 GiB，swap 满了，自己被换出去。
* 现在只靠页缓存里的 GGUF（10.4 GB）。KV 的读写全走 O_DIRECT，不跟它抢。

### 9.4 顺带发现：运行时专家暂存槽的竞争（`deepseek_v2_runtime.py`，本地仓库 HEAD 同样有）

**现象**。流式 prefill 与常驻缓存对比，第 0–20 层的 KV 逐字节相同，第 21–26 层不同，logits 也不同
（`stream_check_131072_before_fix.json`）。为了分清是哪边的问题，在同一个进程里把同一份 128K 文档 prefill 三遍：
两遍走原路径（全常驻），一遍走流式。每个块、每一层记一个查询的校验和（`a2_determinism.py`，217 个点）。

| | 修复前 | 修复后 |
|---|---|---|
| 原路径第 1 遍 vs 第 2 遍 | **第 0 块第 2 层起就不同**（即第 1 层 MoE 之后；194/217 个点不同） | 全部相同 |
| 原路径第 2 遍 vs 流式 | 全部相同 | 全部相同 |
| logits（三遍） | `c06a72c9…` / `73264de7…` / `73264de7…` | `80cff8f1…` ×3 |

所以流式路径本身是精确的，原路径自己不确定。修复前热起来以后两遍"一致"的 `73264de7…` 也不对：修复只是多等了事件，
没有竞争时不改变任何数值，修复后三遍都是 `80cff8f1…`。推断：热起来以后时序稳定，每遍都在同样的地方被搅乱。

**原因**。`GGUFExpertStore._stage_experts` 用两个锁页暂存槽轮流装专家字节，再 `non_blocking` 拷上 GPU。下一次往同一个槽
里写之前，它要等这个槽上一次拷贝的事件（`previous_copy.synchronize()`）。

非流水线分支（`load_experts`、decode 用的 `load_packed_experts` 都走这里）先给 gate/up 记了事件，随后为了"消费端不用等"
把 `gate_ready` / `up_ready` 置成 `None`，再把这两个 `None` 存成了槽的事件。于是：

* 下一次用这个槽时不再等；
* CPU 可能在 GPU 还没执行上一次 H2D 时，就把下一组专家的字节写进锁页缓冲；
* GPU 上传的是错的专家。

专家常驻显存时（4080 SUPER 的 3M / 4M）prefill 不走这条路。专家流式时每组专家都走：A2 是这样，4080 SUPER 上
1M / 2M 那几次也是。那几次是否真的触发过，没有验证。

**修复**（`a2_gate/lc10m/deepseek_v2_runtime_staging_fix.diff`，+14 −4，多数是注释）：

* 三个事件照旧记下，存成槽的事件，供下一次填槽前等；
* 交给消费端的仍是 `None`，消费端行为不变。

修复后：

* `moe_prefill` 对同一个 16K 输入连跑 8 遍，三层各只有 1 个输出校验和；
* prefill 速度不变（242.9 vs 237.2 s / 128K）。

本地仓库的 `deepinfer/` 是移植基准，§8 规定只读，所以只在 A2 的工作副本里修，补丁放在本地。要不要合进仓库，由用户定。

### 9.5 验证（A2 实测，128K 文档，16K 窗口，DCA）

| 检查 | 对照 | 结果 |
|---|---|---|
| V1 `a2_stream_check.py` | 常驻缓存 vs 流式 + 在 49,152 处停下再 `resume` | 27 层 latent/scale/pe 盘上字节**全部相同**；logits、extents、token 记录全部相同；`disk_reads = 0` |
| 确定性 `a2_determinism.py` | 见 9.4 | 修复后 3 遍 217 个校验和全部相同 |
| V2 `a2_locate_check.py` | `latent_reread.locate` 逐个跑（常驻缓存） vs `locate_many`（盘 → 分层暂存，70,000 槽位放显存、其余锁页） | 5 个查询（中性 16 token、问题 17、问题 + 256 token、带 `score_tokens` 的 16、`sum` 归约 17）块质量**逐位相同** |
| locate kernel 参数 `a2_locate_tune.py` | 默认（32/32/8 warps/1 stage） vs 24 组 | `num_warps=4` 快 1.41–1.54×，质量与注意力输出**逐位相同**；改块大小更快的几组都不再逐位相同（相对差 2–3e-6），不用 |
| V3 `a2_answer_check.py` | `needle_complex.answer_questions` 逐题跑（常驻缓存、默认 8 warps） vs `BatchedScorer` 三线程（流式缓存 + `DiskStager` 预取、显存只给 160 MiB、4 warps）；MK / 2H / VT，rounds ≤ 3，max_new 512 | 3 题的记录**全部相同**：回答原文、命中、定位、轮数、每一轮读回的块 / 行 / 回答。两边都是 MK 全对、2H 全对、VT 5/5 但带上了 4 个干扰链名字（rounds 封顶 3 轮所致，两边一样）。5 个 pass，见下 |

V3 的 5 个 pass 也暴露了一处浪费。第 2 轮起，每题先定位「问题 + 回答」，再定位「Answer: …」：

* 两个查询都由上一轮的回答决定，却是先后调用的，于是各占一个 pass；
* 128K 上 pass 2 是 3 个查询 / 572 token，pass 3 是 3 个查询 / 49 token；
* 到 10M，每个 pass 都要把 165 GiB 读一遍。

`latent_batch._companion` 在第一个调用时就从调用者的帧里读出 `final_query` / `final_rows`，两个一起进同一个 pass。

* 结果照样写进备忘，第二个调用直接命中；
* 猜错的代价只是多算一个，真实的请求照常排进下一个 pass；
* 数值不受影响，因为每个查询的运算与同批里有谁无关（V2）。

### 9.6 10M 的成本：实测 + 由实测推算

一层 10,002,048 槽位的实测（`a2_fit_10m.py`，随机 fp8，与 `bench_locate.py` 同理：定位耗时与内容无关）：

| 项 | 值 |
|---|---|
| 最大查询（298 token）时的分层暂存 | 显存 4,551,165 槽位（2.78 GiB），锁页内存 5,450,883（3.33 GiB），块质量缓冲 2.78 GiB |
| 峰值 | 显存：进程 8.68 GiB，卡上还剩 1.36 GiB（qwenjev 照旧）；内存：进程 RSS 6.2 GiB，MemAvailable 13.2 GiB |
| 一层定位：298 token | **27.5 s**（3.78 TFLOPS） |
| 一层定位：17 token | **5.2 s**（锁页部分每个查询都要再过一遍 PCIe） |
| 从盘暂存一层（6.1 GiB） | ≈ 130 s（V2 实测 47 MB/s）；有预取时与上一层的计算重叠 |

推算 10M 全套（21 题、rounds 8，与 4M 相同设置，编码窗口 16K）：

| 阶段 | 估计 | 依据 |
|---|---|---|
| prefill 611 块 | 5.3–6.6 h | 31–39 s/块（V1 两侧） |
| pass 1：21 题 + 中性基线 | ~1 h | 每层 22 × 5.2 s 计算 ≈ 盘读 130 s |
| 第 1 轮重读 + 作答 | ~0.4 h | 128K 上每题每轮约 1 min（V3） |
| pass 2：21 × (298 + ~16 token) | ~5.2 h | 每层 21 × 32.7 s，计算受限 |
| 第 2 轮重读 + 作答 | ~0.4 h | 同上 |
| VT 之后每一轮 | 每轮 ~1 h | 盘读受限；4M 上 VT 走了 3–4 轮 |
| **合计** | **约 14–18 h** | 让出 GPU 的时间另计 |

### 9.7 10M 这一次没有跑：需要用户点头

* 本会话最后一步是启动 `run_10m.sh`。auto mode 的分类器拦下了，判为 "Destructive or Unwanted Actions"。
* 这一步确实与用户的长期约束「不要跑长任务占卡」冲突：
  * 上表约 14–18 h，期间显存占到 8.7 GiB；
  * 不过有 `--yield`，qwenjev / ComfyUI 一有请求就停下来让卡。
* 所以没有绕过去，只把它之前能做的都做完、验证完。

启动（在 A2 上；可停可续，再跑一遍同一条命令就从检查点接着来）：

```sh
setsid nohup /root/di_work/lc10m/run_10m.sh needle_10m > /dev/null 2>&1 < /dev/null &
# 日志 /root/di_work/lc10m/runs/needle_10m.log，内存 / GPU 采样 needle_10m_mem.log，结果 needle_10m.json
# 停：pkill -f '[s]cripts/needle_10m.py'   （prefill 每 8 块、定位 pass 每层都有检查点）
```

只想先编码、问答另找时间：加 `--phase prefill`，之后用 `--phase answer`。想先少问几题：`--limit 5`，即每类一题，pass 2 约降到 1.3 h。

盘上会占 165 GiB（`/root/di_work/lc10m/kv10m`）。现在剩 479 GB。

### 9.8 文件

A2，`/root/di_work/lc10m/`（不是 git）：

* `src/`：从 `/opt/diq/lc/src` 复制的工作副本，新文件与上面相同。
  * 唯一改动的原文件是 `deepinfer/moe/deepseek_v2_runtime.py`，md5 f80acfb3…，见 9.4；
  * 回滚点 `deepseek_v2_runtime.py.orig-20261128-lc10m`，md5 01930afb…。
* `runs/`：上述全部日志与 JSON。
* `check_kv/`、`det_kv/`、`answer_kv/`：三份 128K 测试缓存，各 2.5 GB，可删。
* `/opt/diq/lc/src`、`/opt/diq/kvcache` 是前一次尝试留下的，没动。

本地，`aether/a2_gate/lc10m/`：

* `src/`：三个新模块 + 全部脚本；
* `deepseek_v2_runtime_staging_fix.diff`；
* `run_*.sh`；
* `runs/`：A2 上各检查的日志与 JSON 拷贝。

本地仓库的 `deepinfer/`、移植层 `aether/*.ae`、Aether 编译器都没动；`git status` 只有原来那些未跟踪项。

## 十、A2：批量解码，Nyx-RP-9B 聚合吞吐 300+ tok/s（2026-11-28）

用户给的题目：让 A2 上的推理吞吐达到 300 tok/s（当时 Nyx-RP-9B plain 28.3–29.2，MTP-1 最高 48.2，见 5.4）。

**口径：64 路序列一起 decode 的聚合吞吐。** 不是单序列。单序列 decode 每个 token 都要把 5.93 GiB 权重读一遍，
5.4 已实测贴在带宽墙上（约 30 tok/s）。单路做到 300 tok/s 要约 1.8 TB/s，A2 只有 200 GB/s，**物理上不可能**。

批量能做到，靠的是摊薄权重读取：

* 64 路共用一次权重读取，一步就从"读带宽受限"变成"算力受限"；
* 一步是 7.9e9 MAC × 64，fp16 tensor core 在 997 MHz 下峰值 10.1 TFLOPS；
* delta-net 每路有 48 MiB 的 fp32 状态，每步要读一遍、写一遍，这部分仍受带宽限制。

本章没有改 Aether 代码、移植层，也没有改本地仓库的 `deepinfer/`。A2 上：

* 没碰 `qwenjev`，没碰 `thermal-governor` / `thermal-guard`，也没碰 `/opt/diq`；
* 快路径原文件 `fast.py` / `kernels.py` / `ops.py` 本章也没改，只是 import。
  * 本章收尾时的 sha256 前缀：`e32df49d…` / `6aeeac14…` / `6737bdd9…`。
* 新代码全在 A2 的工作副本 `/root/di_work/src/deepinfer/qwen35/`。

### 10.1 结论（实测）

| 配置 | 吞吐 | 步长 | 时钟 / 温度 / 功率（decode 期间 nvidia-smi 0.5 s 采样） | 出处 |
|---|---|---|---|---|
| **B=64，decode，256 步，冷机起跑** | **334.5 tok/s** | 191.33 ms | 997 MHz（最低 997），最高 71 °C，34.8 W | `batch7.json` |
| **B=64，批量 prefill + 256 步，端到端** | **309.8 tok/s**（生成 token ÷ 总墙钟，prefill 计入）；处理量 334.9 tok/s | 191.07 ms | 997 MHz（最低 997），最高 69 °C，34.2 W | `batch8.json` |
| B=64，decode，256 步（v7 GEMM） | 334.5 tok/s | 191.32 ms | 未采样 | `batch5.json` |
| B=64，decode，128 / 256 步（v5+v6 GEMM） | 318.1 / 314.5 tok/s | 201.2 / 203.5 ms | 未采样 | `batch3.json` / `batch4.json` |
| B=48，decode，128 步（v5+v6） | 303.8 tok/s | 158.0 ms | 未采样 | `batch3.json` |
| B=64，decode，128 步（v3 GEMM，起点） | 265.5 tok/s | 241.0 ms | 未采样 | `batch2.log` |
| B=16 / 32，decode（v3） | 155.8 / 219.2 tok/s | 102.7 / 146.0 ms | 未采样 | `batch1.log` |

说明：

* "decode"吞吐 = 64 路 × 步数 ÷ decode 墙钟，不含 prefill，与 5.4 的单路 28.3–29.2 同一口径。
  那一档的 prefill 是逐条走 `FastQwen35.prefill`：64 条、约 22 token，共 17.2 s。
* "端到端"那一行从空状态开始计时：
  * 提示词由批量步本身逐 token 喂入（`generate_batched`，10.2.4），没有单路 prefill；
  * 64 路共 280 步：24 步吃提示词、其后至少 256 个新 token；
  * 共生成 16,572 个 token，用时 53.5 s。

**温度是持续吞吐的上限，见 10.5。** 上表都是 governor 允许 1000 MHz 时（< 79 °C）测的。

* 满载连续跑几分钟后会越过 79 °C（冷机 61 °C 跑 66 s 到 71 °C），governor 把天花板降到 700 / 500 MHz，吞吐随之掉到 253 / 210 tok/s；
* 单路 decode 功率低，不会触发，所以 5.4 的单路基线也是在 1000 MHz 下测的。

### 10.2 做法

#### 10.2.1 结构（`batch.py`，`BatchDecoder`）

* **权重只有一份。** 用一个 `FastQwen35(enable_draft=False, kv_cache="f16", embed_on_host=True)`，直接读它的 GEMV 布局（Q4R / Q6R），不复制。
  * 4.78 GiB 在显存里，token embedding 的 546 MiB 放主存；加载后空闲 5.19 GiB。
* **每路状态分开。**
  * delta-net 状态 `S[层] [B][32][128][128]` fp32，原地更新：一个 block 只动一个 (头, 序列)。
  * conv 历史 `[2][B][3][8192]`：按步数奇偶轮换。q/k 通道被同一 key 头的多个 value 头读，原地写会有竞争。
  * 注意力 K/V `[B][ctx][4][256]` fp16。
* **一步是一个 CUDA graph**（`capture`）：
  * embed → 32 层 → 末层 norm → head → argmax（并列取小 id，与单路采样器一致）→ `bforce` → `badvance`；
  * `bforce` 让提示词期间的下一 token 换成提示词本身；
  * `badvance` 把每路位置 +1，步计数 +1。
* **每层的矩阵按"量化类型 × 输入"分组**，一组一个 launch，最多 4 段：
  * delta-net 层：qkv+z+β+α 一组，Q6_K 的 qkv 另成一组；
  * 注意力层：q+k+v 一组；
  * gate+up 一组，down 一组；
  * ssm_out / attn_output 一组，**累加进残差 x**。

#### 10.2.2 GEMM：W4A16 tensor core（`batch_kernels.py`）

* 直接读 Q4R / Q6R 原布局，反量化成 fp16，送 `mma.sync.m16n8k16`，fp32 累加。
* 激活按"字节对"次序（XP2）排：
  * 一个字节的两个 4-bit 权重相隔 32 个位置（Q4R、Q6R 都是），
  * 一条 `lop3` 就能把 4 个字节拆成两个 half2 的 `1024+q`。
* 反量化只舍入一次：
  * `(1024+q) − 1024` 是精确的；
  * 再做一次 HFMA2，乘以 `d·sc`、加上 `−dmin·m`，这两个系数先各自舍入成 fp16。

| 版本 | 改了什么 | 一步矩阵（T=64） | 证据 |
|---|---|---|---|
| Triton 原型（`batch_gemm.py`） | `tl.dot` | 408 ms → 157 tok/s（仅矩阵） | `bgemm1.json` |
| v1 | 手写 CUDA，128 行 tile | 291 ms → 220 | `bgemm2.json` |
| v2 | cp.async 双缓冲、多矩阵段表、确定性 split-K（`bgemm_reduce` 按序求和） | 212 ms → 302 | `bgemm3.json` |
| v3 | `lop3` 反量化；Q4R 256 行 / 8 warp，Q6R 192 行 / 6 warp | 175 ms → 366 | `bgemm4.json` |
| v4 | 每步一次 barrier、cp.async 地址每 CTA 只算一次 | **无改进**（与 v3 逐位相同） | `bgemm5.json` |
| v5 | 见下"v5 为什么快" | 154.7 ms（−12.6%，与 v3 **逐位相同**） | `bgemm5b.json` |
| v6 | Q6R 改 256 行 / 8 warp：去掉 padding，用 XOR swizzle 保持零 bank 冲突（ql 的 16 B 块 `q ^ ((r>>1)&3)`，qh 的 8 B 单元 `q ^ ((r>>2)&1)`）；head 23.0 → 17.8 ms | 149.4 ms（与 v5 **逐位相同**） | `bgemm6.json` |
| **v7（生产）** | stream-K，见下 | 按真实量化组成（30 来个 Q6_K 层矩阵）155.7 → **141.2 ms** | `bgemm7.json` |

**v5 为什么快：**

* scale 改用 half2 算：PRMT 拼出 `1024+byte`，一条 HFMA2 得到精确整数（或 /16），一条 HMUL2 乘 d。
  * 这与原先"fp32 乘、再 `__float2half2_rn`"是同一次舍入，结果相同；
  * 不再占慢的 I2F / F2F 转换单元。
* scale 在用到它的那个 q 处才算。
* 下一级的 cp.async 拆成三段、无分支，插在本级前两组 MMA 之间。
* 整块 tile 写回时不做逐元素边界判断。

**v7（stream-K）的做法：**

* 每个 SM 一个 CTA，把一组矩阵的 (256 行 tile × 超块) 工作量切成等长的连续段。
* 跨两个 CTA 的 tile，各段把 partial 写进 workspace，由 `bgemm7_fixup` 按段序相加。结果确定。
* 每次 launch 末尾那一波不再空转；split-K 的整片 reduce 也大多省掉了。

**怎么找到瓶颈的（都在 `runs/`）：**

* **钟没降。** `clock1.log`：GEMM 满载时 SM 997 MHz、29.3 W、61 °C，无任何 throttle 原因。
  * 纯 MMA 峰值 10.0–10.2 TFLOPS（`ablate1.log`），2 warp / 调度器就能跑满。
* **消融：数据通路占 16–22%，反量化只占 4%。** 对象是 v3 的 gate+up、T=64（`ablate1/2.log`）：

  | 变体 | 时间 | 吞吐 |
  |---|---|---|
  | 基线 | 1.963 ms | 6.56 TFLOPS |
  | 不反量化 | 1.881 ms | 6.85 |
  | 不加载 | 1.656 ms | 7.78 |
  | 不加载且不 barrier | 1.542 ms | 8.36 |

* **Nsight Compute（`--clock-control none`，不动时钟）：**
  * v3 Q4R：tensor 管线 67.2% 忙，调度器 73% 的周期没有可发射的 warp；
  * 每条指令 7.5 周期，其中等管线 3.53、固定延迟依赖 1.51；
  * Q6R：45.4%，barrier 等待 0.95。
  * SASS（`dump_sass.py` + `cuobjdump`）显示：每个 barrier 后先有 137 条非 MMA 指令（scale 转换），外加带分支的 loader 代码，第一条 HMMA 才出现。
  * 8 个 warp 锁步执行，tensor 管线就空着。
  * v5 之后 Q4R 升到 77.0%，指令数 19.9M → 15.9M（`ncu_stall5.log`）。
* **int8 tensor core 试过，否决（`imma1.log`）。**
  * IMMA 峰值 20.1 TOPS，是 fp16 的 2 倍；
  * 但 Q4_K 每 32 个权重一组 scale，float 收尾每输出每组要 4 条指令。
  * 加上之后只剩 6.6–6.9 TOPS，不比 fp16 快。
  * 与单路 dp4a GEMV 逐位一致的版本更慢：每 16 个权重就要做一次 float 运算。

#### 10.2.3 其余 kernel

* **`bgdn_step`（delta-net 一步）**：即 `ops.py` 的 `gdn_body`（T=1），grid 加一维放序列。
  * 一个线程持有状态的一列（128 个 fp32 寄存器）。
  * 求和次序与单路相同：顺序 FMA。
  * 实测每层 1.95 ms，状态带宽 138 GB/s，是拷贝带宽 167.7 GB/s 的 82%（`gdn1.log`）。
  * 试过把 conv 和 norm 提前、限 168 寄存器（`bgdn_step2`）：逐位相同，但溢出 464 B，慢到 2.87 ms，没用。
* **`battn_prep` / `battn_decode` / `battn_combine`**：即 `ops.py` 三个注意力 kernel，每路有自己的位置和 key 数。
  * split-K 8 段，chunk 32。
* **`to_xp2`**：RMSNorm / SiLU·门，输出 XP2 次序的 fp16。
* **`argmax_rows`**：并列时取小 id。

#### 10.2.4 批量 prefill（`generate_batched`）

* 从空状态起，提示词也走批量步，每步每路一个 token；
* `bforce` 在 `pos+1 < len` 时把 argmax 换成提示词的下一个 token；
* 提示短的序列先开始生成。

一步 191 ms 管 64 路，22 token 的提示 24 步就吃完。单路逐条 prefill 要 17.2 s，这里只要约 4.6 s。

长提示（几百 token 以上）不该这么喂：每个位置都要整整一步。那种情况应改走 `load()`（单路 prefill 后拷进槽位），或者另写分块的批量 prefill（未做）。

#### 10.2.5 一步的时间分布（B=64，eager 逐 kernel 计时，`profile64b.json`）

这是 v5 + v6、v7 之前的数。

| kernel | 时间 | 占比 |
|---|---|---|
| Q4_K GEMM（112 次 launch） | 100.4 ms | 49.9% |
| delta-net（24 层） | 46.5 ms | 23.1% |
| Q6_K GEMM（33 次，含 head） | 40.9 ms | 20.3% |
| split-K reduce | 4.6 ms | 2.3% |
| `to_xp2` | 4.5 ms | 2.2% |
| 注意力三件套 | 2.6 ms | 1.3% |
| argmax | 0.9 ms | 0.4% |
| **合计** | **201.3 ms** | |

起点 v3 时是 241.1 ms（`profile64.json`）。v7 之后实测 191.3 ms 一步。

### 10.3 正确性

**GEMM 精度。** 与"fp16 反量化权重 × fp16 激活、fp32 参考"比：

* v7 的最大相对误差 2.7e-4–4.7e-4；
* 覆盖 T ∈ {1, 9, 48, 64}、CTA 数 ∈ {10, 7, 3}、三种行数（含不满 tile 的 300 行）、两种量化；
* 两次运行逐位相同（`bgemm7.log`）；
* v4 / v5 / v6 与 v3 在同样的组合下 `torch.equal`。

**与单路贪心逐 token 比。** 单路即 `FastQwen35.generate`，plain，int8 激活的 dp4a GEMV。8 条序列、各 257 token：

| 序列 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 首个不同位置 | 236 | 235 | 48 | 202 | 21 | 25 | 2 | 13 |
| 单路在该位置的 top-2 logit 差 | 0.018 | 0.098 | 0.016 | 0.062 | 0.025 | 0.008 | 0.027 | 0.071 |

* 每一处分歧都发生在单路自己几乎平票（差 < 0.1 logit）的位置。
* 原因是数值路径不同：批量用 fp16 激活，单路用 int8（q8_1）激活。
  * 这不是错误，也不能消除。逐位对齐的版本见上，比 fp16 还慢。
* v6、v7、v7 + 批量 prefill 三种跑法（256 步、8 条）给出完全相同的这 8 个分歧点（`batch4/5/7/8.json`）。
  v3 只在 128 步、4 条上比过：序列 2 同样在 48 处分歧、margin 0.0163，0 / 1 / 3 在 129 个 token 内全同（`batch1/2.log`），与之一致。

### 10.4 显存（B=64，ctx ≈ 290）

| 项 | 量 |
|---|---|
| 权重 | 4.78 GiB |
| 64 路状态 | 3.95 GiB：delta-net 3.0 GiB，conv 0.28 GiB，K/V 0.56 GiB（8 层 × 64 路 × 289 位置 fp16），logits 0.06 GiB，激活 / workspace 其余 |
| 剩余空闲 | 1.0–1.23 GiB |
| qwenjev | 4.1 GiB，未受影响 |

再加 16 路就要多 1 GiB，所以 B=64 是这张卡的上限。GEMM tile 的 N 也正好是 64。

### 10.5 温度：持续吞吐的上限

governor 是 `/opt/llama/thermal-governor.sh`，每 10 s 跑一次（只读查看，未改）：

| 温度 | 时钟天花板 |
|---|---|
| < 79 °C | 1000 MHz |
| 79–82 °C | 700 MHz |
| ≥ 83 °C | 500 MHz |

≥ 88 °C 时还会停掉 `llamacpp-nyx`。

A2 是被动散热，满载批量解码约 34–35 W，空闲约 17–19 W。

**冷机起跑：**

* 61 °C 开始，prefill 加 256 步 decode（约 66 s）后到 71 °C，全程 997 MHz（`batch7.json`）。

**连续跑**（`batch6.json`，起点 76 °C，即上一次跑完的余热）：

| 配置 | 平均时钟 | 吞吐 |
|---|---|---|
| B=48 | 751 MHz | 238.7 tok/s |
| B=64 | 697 MHz | 253.0 tok/s |
| 再一次 B=64 | 577 MHz（最低 495） | 210.3 tok/s |

到 83 °C 后就稳定在 700 / 500 MHz 两档之间。

**估算：持续 300 要什么**（推算，不是测量）：

* 按上面几点粗拟，79 °C 以下能长期散掉的功率约 31 W。
* 现在每 token 的动态能耗约 (34.8 − 17) W ÷ 334.5 ≈ 0.053 J。
* 要在 ≤ 31 W 下持续 300 tok/s，动态能耗得降到约 0.048 J/token（再省 ~10%）。
* 另一条路是 700 MHz 下 GEMM 跑到 tensor 峰值的约 92%（现在平均约 71%）。
* 两条都超出本章已做的。

散热和 governor 阈值是硬件 / 运维的事，按用户要求没有动。

### 10.6 复跑

在 A2 上跑，先等温度 < 65 °C。一次约 3 分钟；`--check 8` 另加约 1.5 分钟单路对照。

```sh
cd /root/di_work/batch
setsid nohup ./run_b.sh runs/batchX.log scripts/batch_bench.py --batches 64 --steps 256 --check 8 \
  --out runs/batchX.json > /dev/null 2>&1 < /dev/null &
# 端到端（批量 prefill）：再加 --prefill batched
# 逐 kernel 时间：./run_b.sh runs/p.log scripts/batch_profile.py --batch 64
# GEMM：scripts/bgemm7_bench.py（v7 对 v6，含精度 / 确定性检查）；scripts/gdn_bench.py（delta-net）
```

### 10.7 文件

**A2：**

* `/root/di_work/src/deepinfer/qwen35/`：
  * `batch_kernels.py`，sha256 前缀 `977986bc…`；
  * `batch.py`，`7c9c546b…`；
  * `batch_gemm.py`（Triton 原型），`a3546a9c…`。
* `/root/di_work/batch/`：`scripts/`、`run_b.sh`、`run_ncu*.sh`、`runs/`（全部日志、JSON、cubin、SASS）。

**本地，`aether/a2_gate/batch/`：**

* 上述三个源文件（sha256 与 A2 一致）；
* 全部脚本与 `run_*.sh`；
* `runs/` 下 31 个日志和 JSON 的拷贝。

### 10.8 没做 / 局限

* **只有贪心（温度 0）。** 没有 top-k / top-p 采样。
* **没有停词，也没有槽位回填。** 每路都生成满步数，不做连续批处理，序列结束后也不补新请求。
  * 线上服务要加：EOS 检测、退槽、单路 `load()` 填新序列。
* **B 最多 64。** 受 GEMM tile 宽度和显存限制。
* **ctx 在建对象时定死。**
* **批量 prefill 只适合短提示。** 见 10.2.4。
* **delta-net 只到拷贝带宽的 82%**，GEMM 平均约 71% tensor 峰值，两处都还有余量。
* **持续满载受温度限制**，见 10.5。
