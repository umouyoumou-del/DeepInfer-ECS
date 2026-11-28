# 勘定报告：方案 §4.5.6 三个接入点

> 对应《单用户 300 TPS 融合方案》§4.5.6「接入 ECS 的三个点」。
> 本文 §0–§6 是**勘定与设计草案**（成文于落地前）；§7 是**拍板结论与落地实测**，
> 已全部实施，代码见 `apps/spec_paged_scheduler.py`、交接见 `aether/HANDOFF_P6.md`。
>
> 阅读顺序建议：先看 §7（结论），需要背景再回看 §1–§6。


## 0. 一句话结论

方案 §4.5.6 要求把 `draft_policy`（控制面，已在 Aether 侧移植并 169 条断言钉死）挂到
`apps/paged_scheduler.py` 的**三个点**。但**真正的加速链路（草稿模型前向 + 拒绝采样）属于
数据面**，而方案 §7 把 P2 拆成两段：控制面（α/k/域/n-gram/冷却）与数据面（草稿前向 + 拒绝
采样 kernel）。本轨道（Aether/控制面）能且只能完整落地**控制面的接线 + 一个以 target 自身
为草稿的参考实现**（数学上与 target-only 逐位等价，用来验证接线正确性，但**不提速**）。

因此建议按「参考实现先通、真加速器后插」的方式落地，本报告给出**两种接入形态**供决策。

## 1. 现状事实（全部实测）

| 事实 | 证据 |
|---|---|
| `apps/paged_scheduler.py` 位于**仓库顶层**（57 KB），Python + Torch 生产代码 | `wc -c apps/paged_scheduler.py` = 57393 |
| `aether/` 下**没有**对应调度器；Aether 轨道只有我移植的控制面核 | `ls aether/apps` 无 scheduler |
| 调度器内**零**处 speculative / draft / ngram / accept_mask 代码（全新接入） | `grep -i "specul\|draft\|ngram" apps/paged_scheduler.py` → 空 |
| 调度器是**逐 token** decode：每步对每请求产 1 个 token | `_prepare_decode_work` 用 `new_tokens=1`、`input_ids=[[generated_ids[-1]]]` |
| 数据面**已能承载** q_len>1 的一次前向 | `qwen2.py:409` 组 `causal.unsqueeze(1) & paged_valid`；`PagedLayerKVCache.update` 按 `token_count` 写；`valid_lengths = seq_lens + new_tokens` |
| 控制面**正源**是 `aether/oracle_draft_policy.py` 的 Python `DraftPolicy` / `NgramIndex`（与 169 条 Aether 测试逐条对齐） | `oracle_draft_policy.py:167-312` |
| 测试台是**纯 CPU 微型 Qwen2**（2 层、hidden=32、vocab=64），可做真实端到端 | `tests/apps/test_paged_scheduler.py:29-84` |
| 现有 **11** 个调度器测试全部 CPU、无 GPU 依赖（初稿误记为 10，实测 11 个 `def test_*`） | `pytest tests/apps/test_paged_scheduler.py` |

## 2. 方案原文（§4.5.6 + 相关）

三个接入点：

| 位置 | 方案要求的动作 |
|---|---|
| `_admit` / batch 组装 | 取档位与该 batch 的 `k` |
| decode 循环 | 按档位取草稿（n-gram 从上下文查 / 1B 前向 / 4B 半自回归） |
| 验证后 | 回填 `(accepted_mask, step_ms)`，更新 α 与 `T_base` |

**batch 对齐是坑（§4.5.6 末段，原文）**：

> 同一 batch 内草稿只跑一次、padding 到 `k_max`，草稿成本按 `k_max` 付一次，各请求只享受
> 各自的 τ。`k_max` 必须由 batch 内**最保守**的域决定（混进一个数学请求就把上限压到 3），
> 否则长尾请求拖垮整批。

这条恰好对应 Aether 侧已实现的 `batch_k(ks) = min(ks)`（`draft_policy.ae:160`）——
batch 内取最小 k，就是「最保守域决定 k_max」。

## 3. 落点设计（逐点）

### 接入点①：`_admit` —— 只挂「域 → tier 上限」，不挂运行态 k

- `_admit` 单请求调用，**没有 batch 上下文**，算不出 batch 的 `k_max`（那是 k 的语义）。
- 所以 `_admit` 阶段只做两件无状态的事：给请求打上 `domain`（见 §4 风险）并按
  `select_tier` 的域上限预先夹一个「档位天花板」写进请求字段。
- 真正的 `k` 在 decode 组装时按 batch 计算（接入点②）。

### 接入点②：decode 组装 + 循环 —— 主战场

现有链路：
```
_prepare_decode_work() → 1 token/请求 → _launch_decode_work() → _finish_decode_work()
                                                     └ _accept_token() 逐 token
```

改造后的「推测解码」链路：
```
_prepare_decode_work():
  for req in ready:
      k_req = policy.k_for(tier, domain, position)     # α/k/冷却/迟滞（控制面）
  k_max = batch_k([k_req ...])                          # §4.5.6 最保守
  for req in ready:
      draft[req] = proposer.propose(req.history, k_max) # 草稿来源可插拔
  → 组装 input_ids = [last_tok, *draft]  (q_len = k_max+1)，一次前向
_launch_decode_work(): 一次 forward，得 (k_max+1) 行 logits
_finish_decode_work():
  for req in ready:
      accept_len = verify(argmax 链 vs draft, 采样值)   # 拒绝采样 / 贪心链式验证
      policy.record(tier, domain, position,
                    accepted=accept_len, drafted=k_max, step_ms=...)  # 接入点③
      for t in accepted_tokens: _accept_token(req, t)
```

**关键约束（已核实）**：
- 数据面 OK：`make_views(..., new_tokens=k_max+1)` + `PagedLayerKVCache.update` 按 `token_count`
  写；`_ensure_decode_blocks` 需按 `cached_tokens + (k_max+1)` 扩容。
- 采样一致性：现有 `runtime._sample` 是逐行采样，可对 `logits[:, i, :]` 逐行调用；
  **贪心（temperature=0, argmax）下链式验证与逐 token 解码逐位等价**——这是可对拍的基石。
- stop / max_new_tokens 截断：接受的 token 逐个走 `_accept_token`，天然复用现有 stop 逻辑。

### 接入点③：验证后回填 —— `policy.record`

- 完全复用 Aether `DraftPolicy.record(tier, domain, position, accepted, drafted, step_ms)`。
- `step_ms` 用现有 `_work_elapsed(work)`（already in ms? 需核对单位：`observe("decode_step_seconds")`
  是秒，`record` 期待毫秒 → 需 ×1000 或改传秒，落点时统一）。
- `tick` 每步 `advance()`，驱动冷却窗口。

## 4. 两种接入形态（供决策）

### 形态 A：目标模型自草稿（参考实现，**推荐作为第一步**）

- `proposer` = 「用 target 自己的 argmax 连续前向 k 次」当草稿。数学上 τ 恒等于真实接受长度，
  **输出与 target-only 逐位等价**，可 100% 对拍。**不提速**（草稿比验证还贵），但：
  - 把**三处接线、batch 对齐、k_max 保守取、α 回填、冷却、n-gram 索引**全部跑通并测死；
  - 正好对应方案 §7 P2 验收的「输出与 target-only 分布对拍一致」那一关；
  - 纯 Python + CPU 可测，无需 GPU、无需草稿模型权重。
- 这是「控制面接线」的最诚实交付：证明管线对，不谎报加速。

### 形态 B：n-gram 草稿（零成本档，**能真提速的唯一天然档**）

- `proposer` = `NgramIndex.propose(history, k)`（已在 Aether 实现并测死）。
- n-gram 是**确定性**的：命中就是命中，验证时「命中即接受」——对重复性高的输出（代码、
  格式化、模板文本）是真实加速；对开放对话常常 miss（τ=1，退化为普通解码）。
- 无草稿模型依赖，CPU 可测，可对拍（n-gram 只在 argmax 与草稿一致时接受，等价性可证）。
- 建议与形态 A **共存**：`tier=NGRAM` 走 n-gram，`tier=DRAFT_*` 暂时退化为形态 A 自草稿，
  等 §4.5.4 的 1B-Q4 草稿模型到位再替换。

### 形态 C：真·1B-Q4 草稿前向（**不在本轨道**）

- 需要草稿模型权重 + 跨模型 tokenizer 一致（方案 §4.5.7-1 红线）+ 草稿前向 kernel。
- 方案 §9 明确「反量化 kernel / MLA 算子 / all-to-all 打包」归 CUDA 数据面。**本轨道不做**，
  只预留 `DraftProposer` 抽象接口让数据面来插。

## 5. 风险与红线（必须先确认）

1. **域分类没有输入源**（最大不确定项）。方案要「域上限：数学 2~3 / 对话 6 / 代码 8」，
   但仓库里**没有域分类器**，`submit()` 也不带 domain 参数。建议：加 `domain` 可选参数
   （默认 GENERAL=1），由上游判定后传入；不擅自内置启发式分类器（那是另一个能力）。
2. **形态 A 不提速**，若误当「已实现 300 TPS」就是谎报。文档必须白纸黑字写清「参考实现，
   τ 与 target 相同，不产生加速」。
3. **step_ms 单位**：`record` 要毫秒，`_work_elapsed` 给秒，接线时统一，否则 α/T_base 全错。
4. **batch 内 position 语义**：`record` 的 key 是 `(tier, domain, position)`，`position` 指
   序列内位置桶（方案 §4.5.5-1「逐位」）。需定义分桶规则（如 `min(pos, N)//B`），否则 α 全
   挤在一个桶。落点时先定一个简单分桶（如按 0/1/2/3+ 四桶）。
5. **冷却窗口用 tick 计数**：`advance()` 每 decode 步 +1，跨请求共享 tick（policy 是全局单例）。
   多请求并发时需要确认这是否符合 §4.5.5-3 的「步」定义（可能是 per-request 步数）。
6. **不改现有非推测路径的默认行为**：必须有一个开关（默认关），关掉时逐位复现当前 11 个测试
   的全部数字，证明零回归。

## 6. 建议的实施切分（若确认推进）

| 步 | 内容 | 验收 |
|---|---|---|
| S1 | `deepinfer/engine/draft_policy.py`：把 `oracle_draft_policy.py` 的 `DraftPolicy`/`NgramIndex`/纯函数**原样搬成生产模块**（唯一正源，禁二份实现） | 与 `oracle` 逐函数对拍 169 条等价 |
| S2 | `deepinfer/engine/spec_decode.py`：`DraftProposer` 抽象 + `NgramProposer`（形态 B）+ `SelfProposer`（形态 A）+ `verify_chain()` | 单测：贪心下 verify_chain 与逐 token 解码逐位等价 |
| S3 | 接线 `paged_scheduler.py` 三点 + 开关（默认关） | 关：10 个老测试数字不变；开：新增端到端对拍测试全过 |
| S4 | 文档 + 测试 | `HANDOFF_P6.md` / `PORTING_STATUS.md` 更新 |

## 7. ~~需要用户拍板的 4 件事~~ → 已拍板的 4 件事

> **本节成文于落地前，保留原提问以便追溯。** 用户三项答复 + 一项由我方按 §6 S1 方案执行，
> 结论如下，并附落地后的实测数字。

| # | 原问题 | 拍板结论 | 落地位置 |
|---|---|---|---|
| 1 | 先做形态 A 打底再叠 B，还是只做 B？ | **A 打底再叠 B（推荐项被采纳）** | `spec_decode.py` 的 `ScriptedProposer`（A）+ `NgramProposer`（B）；`ProposerSet` 同时支持两者共存 |
| 2 | `submit()` 加 `domain` 参数可以吗？ | **可以，加参数（推荐项被采纳）**，由上游判定后传入；**不做内容嗅探** | `apps/spec_paged_scheduler.py::resolve_domain` + `submit(domain=...)` |
| 3 | 控制面正源放 `deepinfer/engine/draft_policy.py` 还是留 aether？ | **放进 `deepinfer/engine/`**（调度器要 import，且 torch 无关） | `deepinfer/engine/draft_policy.py`（380 行） |
| 4 | 动不动 `apps/paged_scheduler.py` 本体？ | **新文件 `apps/spec_paged_scheduler.py` 继承 + 覆写（推荐项被采纳）**，原文件零改动 | `apps/spec_paged_scheduler.py`（582 行） |

### 7.1 落地后的实测（复现命令见 `HANDOFF_P6.md` §2）

```
tests/engine/test_draft_policy.py + test_spec_decode.py        → 43 passed in 3.90s
tests/apps/test_spec_paged_scheduler.py + test_paged_scheduler.py → 26 passed in 13.48s
四个文件合跑                                                    → 69 passed in 16.42s
tests/ 整树（含 §8 环境性失败基线）                              → 4 failed, 299 passed, 94 skipped, 6 errors
```

本轮新增 58 条 pytest 用例（12 + 31 + 15），其中：
* **零回归**：`spec_enabled=False` 时与基类逐位相同，基类 11 个老用例一字未改、全绿；
* **逐位等价**：`spec_enabled=True` + 草稿 100% 命中时，输出 token 序列、步数关系、
  `finish_reason`、`completion_tokens` 与逐 token 路径完全一致，且**步数更少**（不是静默 fallback）。

### 7.2 §5 六条风险的处置结果

| §5 风险 | 处置 | 结果 |
|---|---|---|
| 1. 域分类没有输入源 | 采纳「加 `domain` 参数、不内置分类器」 | `resolve_domain` 只认显式别名 + 索引；`bool` 单独挡掉；非法值抛错 |
| 2. 形态 A 不提速，可能被误报 | **白纸黑字写进三处**：模块 docstring、`ScriptedProposer` docstring、`HANDOFF_P6.md` §10 | `ScriptedProposer` 明确标注「别当成加速实现上报」 |
| 3. `step_ms` 单位（秒 vs 毫秒） | 落点处 `self._work_elapsed(work) * 1000.0` | 已在 §7.3 记为坑位 |
| 4. `position` 分桶规则 | 定 `bucket_position(len(generated_ids))`（实现在 `draft_policy.py`），**决策时定、随 work 带下去** | 见 §7.3 的 bug 记录 |
| 5. 冷却 tick 是「调度步」还是「请求步」 | **取调度步（policy 单例、tick 共享）并在文档写明**，不偷偷改语义 | `HANDOFF_P6.md` §5.3 |
| 6. 必须有开关、默认关、关时零回归 | `spec_enabled` 默认 `False`；三个接入点全部直落基类 | `test_disabled_matches_base_scheduler` 逐位比对 + `decode_steps_total` 比对 |

### 7.3 落地时新发现的三件事（勘定阶段没看到的）

1. **`_finish_decode_work` 里重算 `tier`/`position` 会把 α 记到错误的桶**——回填时
   `generated_ids` 已变长、α 刚被 `record` 改过。必须决策时算好、随 work 带下去。**不报错**。
2. **`ProposerSet` 必须收 factory 而非实例**——n-gram 索引的内容就是「该请求的上下文」，
   共享实例会让 A 的续写污染 B。**同样不报错**，只表现为命中率异常低。
3. **`_ensure_decode_blocks_extra` 必须在算出 `k_max` 之后调**——基类按 `cached_tokens+1`
   预留，一次前向要吃 `k_max+1` 个位置，顺序反了就在数据面炸。

> 另：§1 表里写的「现有 10 个调度器测试」是**误计**，实测 `tests/apps/test_paged_scheduler.py`
> 是 **11** 个 `def test_*`。`apps/spec_paged_scheduler.py` 文件头已同步改成 11。

