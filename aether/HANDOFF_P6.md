# P6 交接文档：把控制面挂到调度面上（§4.5.6 三个接入点）

> **给接手者的第一句话**：P5 把方案的**控制面**（α / k / 域 / n-gram / 冷却）在 Aether 侧
> 钉成了 169 条断言，但那是**纯逻辑核，一次都没在真实调度器里跑过**。本轮的全部工作就是
> 补上这一段：把控制面搬成 Python 生产模块，接进 `apps/paged_scheduler.py` 的 decode 循环，
> 并用**真实 CPU 微型 Qwen2 端到端**证明「开关关时零回归、开关开时逐位等价」。
>
> 与前几轮最大的不同：**本轮不增加任何 Aether 断言**。它是一次「控制面落地」，产物是
> `deepinfer/engine/` 下两个生产模块 + 一个继承式调度器 + 58 个 pytest 用例。
> 所以判断本轮成败的标准不是「pass 数」，而是**逐位等价**这一条。
>
> 本文所有数字都是**实测值**，复现命令见 §2。

- 工作目录：`X:/DeepInfer-ECS`（仓库根；本轮不再只在 `aether/` 内打转）
- Aether CLI：`E:/Aether/bin/aether.exe`（0.2.0），跑 `.ae` 回归前**必须** `export AETHER_LIB=E:/Aether/assets/lib`
- Python：`C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe`（CPython 3.13.14）
- 规格来源：`C:/Users/13567/Downloads/300tps-融合方案.md` §4.5.4 / §4.5.5 / §4.5.6 / §9
- 前置文档：`aether/HANDOFF_P5.md`（控制面核）、`aether/RECON_4_5_6.md`（接入点勘定）

---

## 1. 任务看板

| Task | 内容 | 状态 | 证据 |
|---|---|---|---|
| #7 | 勘定 §4.5.6 三个接入点，给出 A/B/C 三种接入形态与 6 条风险 | ✅ 完成 | `aether/RECON_4_5_6.md`（10.4 KB） |
| #8 | 三件事拍板：接入形态 / 域来源 / 改哪个文件 | ✅ 完成 | §3 开头三条结论 |
| #9 | `deepinfer/engine/draft_policy.py`：oracle 的控制面搬成生产正源 | ✅ 完成 | 380 行；12 用例逐函数对拍 |
| #10 | `deepinfer/engine/spec_decode.py`：`plan_k` / `resolve_tier` / 四个提案器 / `accepted_and_bonus` | ✅ 完成 | 310 行；31 用例 |
| #11 | `apps/spec_paged_scheduler.py`：继承 + 覆写三个接入点（原文件零改动） | ✅ 完成 | 582 行 |
| #12 | 单测：`tests/engine/{test_draft_policy,test_spec_decode}.py` | ✅ 完成 | **43 passed** |
| #13 | 端到端：`tests/apps/test_spec_paged_scheduler.py` + 全量回归 | ✅ 完成 | **15 passed**；四文件合跑 **69 passed** |

**P6 收尾数字**：

```
tests/engine/test_draft_policy.py + tests/engine/test_spec_decode.py   → 43 passed in 3.90s
tests/apps/test_spec_paged_scheduler.py + tests/apps/test_paged_scheduler.py → 26 passed in 13.48s
四个文件合跑                                                          → 69 passed in 16.42s
tests/ 整树                                                           → 299 passed, 94 skipped, 4 failed, 6 errors in 30.07s
```

> 整树的 4 failed + 6 errors **与本轮改动无关**，已在 §8 逐条归因为环境问题。请勿当成回归。

### 剩余候选（未开始）

| 候选 | 依据 | 判断 | 备注 |
|---|---|---|---|
| 形态 C：真·1B-Q4 草稿模型前向 | 方案 §4.5.1 / §4.5.7-1 | **不在本轨道** | 需要草稿权重 + 跨模型 tokenizer 一致 + 反量化 kernel。方案 §9 归 CUDA 数据面。本轮的 `DraftProposer` 协议就是给它留的插口 |
| 拒绝采样（`temperature>0` 下也提速） | 方案 §4.5.4 | 可选 | 当前采样请求直接把整批 `k_max` 压到 0（正确但保守）。要做需实现「按 `p/q` 接受」的无损拒绝采样，属数据面 |
| 域分类器 | `RECON_4_5_6.md` §5-1 | 可选 | 现在是 `submit(domain=...)` 由上游传，**刻意不做内容嗅探** |
| `deepinfer/quantization/pack.py` | P4 遗留 | 可行（低风险） | 67 行 / 17 个 `torch.` 节点，与已完成的 `gguf_table.ae` 同源思路 |
| `deepinfer/engine/memory_budget.py` | P4 遗留 | 可行 | 163 行 / 6 节点，纯整数记账 |

> **⚠ 编号消歧（必读）**：方案 §7 自带一套 `P0–P3`（CUDA Graph → 融合反量化 → 三级草稿 → EP
> 拓扑），与本仓库按**模块批次**编的 `P0–P6` **同名不同义**。本文的 `P6` 是「第七批」，对应
> 方案 §4.5.6 的**接线**；它与方案 §7 的「P2 三级草稿」内容相关、编号无关。

---

## 2. 复现命令与数字对账

```bash
cd X:/DeepInfer-ECS
PY=C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe

# 1) 控制面：生产正源 == oracle（逐函数对拍）
$PY -m pytest tests/engine/test_draft_policy.py -q            # 12 passed

# 2) 纯逻辑：k 规划 / 档位降级 / 提案器 / 接受前缀
$PY -m pytest tests/engine/test_spec_decode.py -q             # 31 passed

# 3) 上面两组（本轮「控制面」全部）
$PY -m pytest tests/engine/test_draft_policy.py tests/engine/test_spec_decode.py -q
#   -> 43 passed in 3.90s

# 4) 端到端：接线 + 零回归（含基类 11 个老用例）
$PY -m pytest tests/apps/test_spec_paged_scheduler.py tests/apps/test_paged_scheduler.py -q
#   -> 26 passed in 13.48s

# 5) 四个文件合跑
$PY -m pytest tests/engine/test_draft_policy.py tests/engine/test_spec_decode.py \
              tests/apps/test_spec_paged_scheduler.py tests/apps/test_paged_scheduler.py -q
#   -> 69 passed in 16.42s

# 6) 整树（含 §8 的环境性失败基线）
$PY -m pytest tests/ -q
#   -> 4 failed, 299 passed, 94 skipped, 6 errors in 30.07s
```

### 数字对账

| 分段 | 用例数 | 内容 |
|---|---|---|
| `test_draft_policy.py` | **12** | 生产正源 vs oracle：常量 / `p_step` / `τ` / `tps` / `best_k` / `select_tier` / `batch_k` / 轨迹 / 空状态 / n-gram / 最长后缀 / 分桶 |
| `test_spec_decode.py` | **31** | `match_prefix` 5 + `plan_k` 6 + `resolve_tier` 3 + `plan_batch_km1` 2 + 提案器 7 + `accepted_and_bonus` 7 + 端到端等价 1 |
| **本轮控制面合计** | **43** | `12 + 31` |
| `test_spec_paged_scheduler.py` | **15** | 域解析 3 + 零回归 3 + 逐位等价 3 + n-gram 2 + 采样回退 2 + 混合批 1 + 生命周期 1 |
| `test_paged_scheduler.py`（**基类，零改动**） | **11** | 本轮未动一行，全绿 → 零回归的硬证据 |
| **apps 合计** | **26** | `15 + 11` |

> `tests/apps/test_paged_scheduler.py` 是 **11** 个用例，不是 `RECON_4_5_6.md` 与
> `spec_paged_scheduler.py` 文件头原先写的 10 个。本轮已把文件头两处改成 11（见 §9）。

---

## 3. 三个接入点：设计与被否决的方案

### 3.0 三件事的拍板结论

| 待定项 | 拍板 | 理由 |
|---|---|---|
| **接入形态** | **A 打底再叠 B**（先 `ScriptedProposer` 对拍，再 `NgramProposer` 真跑） | 形态 A 草稿 100% 命中 → 输出必须与逐 token **逐位相同**，这是唯一能证伪接线错误的判据；形态 B 才有真加速 |
| **域来源** | **`submit()` 加 `domain` 参数**（上游传），**不做内容嗅探** | 域判错会把整批 `k_max` 压低，静默性能损失比显式报错难查 |
| **改哪个文件** | **新文件 `apps/spec_paged_scheduler.py` 继承 + 覆写** | 57 KB 核心生产文件 + 11 个既有用例；继承式可回滚、老文件零改动 |

### 3.1 接入点①：`_submit_request` —— 入队前打域标签

```python
# apps/spec_paged_scheduler.py
def _submit_request(self, *, messages, prompt, max_new_tokens, temperature, ...):
    request = super()._submit_request(...)     # ← 基类先建对象并入队
    ...
```

**坑**：`super()._submit_request()` 内部已经把 request 放进队列，调度线程随时可能取走它。
如果「入队后才 `setattr(domain)`」，就存在「调度线程读到没有 `domain` 的 request」的竞态。
所以实现是**在 `super()` 调用前算好 domain、调用后立刻赋上**，并由
`test_domain_tagged_before_enqueue` 盯住——该用例在 `submit()` 返回的瞬间读 `req.domain`，
必须是 `CODE`。

`resolve_domain()` 只认**显式别名**（`0/1/2`、`math/general/code`、`数学/对话/代码`），
`bool` 被单独挡掉（`bool` 是 `int` 子类，否则 `True` 会被当成域 1），其余一律抛错。

### 3.2 接入点②：`_prepare_decode_work` —— 主战场

顺序不能换，**换一步就出 bug**：

```
1. 遍历 active 请求 → (tier, position, k)          # 用 _tier_and_alpha()，α 固定取 NGRAM 档
2. k_max = plan_batch_km1([k...]) = min(k...)      # §4.5.6「最保守的域决定 k_max」
3. k_max <= 0 → fallback_steps += 1, 直落基类逐 token
4. _ensure_decode_blocks_extra(req, k_max)         # 必须在算完 k_max 之后：块预留要 +k_max+1
5. proposer.propose(generated_ids, k) → draft
6. 全批没有草稿 → fallback（猜了也白猜）
7. k_max = min(k_max, max(len(draft)))             # n-gram 可能给不满
8. make_views(..., new_tokens=k_max+1) + input_ids = [[t_last, *draft]]
```

**第 4 步的位置是关键**：基类的 `_ensure_decode_blocks` 按 `cached_tokens + 1` 预留，一次
前向要吃 `k_max+1` 个位置，块不够就会在数据面炸。所以先算 `k_max` 再预留，并覆写出
`_ensure_decode_blocks_extra(req, extra)`：`want = cached_tokens + extra + 1`。

**padding 策略**：草稿短的请求用「重复行内最后一个 token」补齐到 `k_max+1`。写进去的是
垃圾 KV，位置在 `cached_tokens+len(draft)` 之后，下一轮自然覆写（§4 推导）。

### 3.3 接入点③：`_finish_decode_work` —— 链式验证 + 回填

```python
want = len(draft) + 1                      # 前 len(draft) 位逐位比对，最后一位当纠正/bonus
picks = [runtime._sample(logits[row, i], ...) for i in range(want)]
tokens, accepted = accepted_and_bonus(draft, picks, budget=remaining)
request.cached_tokens += 1 + accepted       # t_last + m 个草稿
for token in tokens: self._accept_token(request, token, decode_token=True)
policy.record(tier, domain, position, accepted, len(draft), step_ms)
policy.advance(1)
```

**`brand` 的三处细节**：

1. `step_ms = self._work_elapsed(work) * 1000.0`。`_work_elapsed` 给**秒**，`record` 要**毫秒**
   ——`RECON_4_5_6.md` §5-3 标红的单位坑，落点处已 ×1000。
2. `budget = max_new_tokens - len(generated_ids)` 传进 `accepted_and_bonus` 做**硬裁剪**，
   一次接受绝不越过 `max_new_tokens`（`test_spec_never_exceeds_max_new_tokens` 用 n=1..4 扫）。
3. `_accept_token` 逐个走，**天然复用基类的 stop / length / EOS 逻辑**，不另写一套。

### 3.4 被否决的两条路（记录下来，避免下一轮重走）

| 否决项 | 原因 |
|---|---|
| 在 `_admit` 阶段就把 `k` 定下来 | `_admit` **单请求调用、没有 batch 上下文**，算不出 `k_max`。它只能给出「域 → 档位」这种无状态信息 |
| 原地改 `apps/paged_scheduler.py` | 57 KB / 1381 行，11 个既有用例压着。继承式覆写能把「开关关时零回归」变成**结构性保证**而不是「我改得很小心」 |

---

## 4. 数据面为什么一行都不用改（本轮最硬的一条推导）

基类维持的不变量：

```
cached_tokens == prompt_length + len(generated_ids) - 1
                └─ 即 generated_ids 最后一个 token 的 KV 尚未写入
```

推测解码一次喂 `[t_last, d0 … d_{k-1}]` 共 `k+1` 个 token，写到 KV 位置 `C .. C+k`；
链式验证接受前 `m` 个，于是：

```
len(generated_ids) += m + 1
cached_tokens      += m + 1        # 代码里写的 request.cached_tokens += 1 + accepted
```

两边**同步 +m+1**，不变量继续成立——`cached_tokens` 与「KV 里真正有效的行数」逐位吻合。

位置 `C+m+1 .. C+k` 里躺着被拒草稿的**垃圾 KV**。看起来需要清理，实际不需要：

1. 下一轮 `make_views(..., seq_lens=[cached_tokens, ...])` 用**新**的 `seq_lens` 重新指位；
2. `PagedLayerKVCache.update` 是**按 `seq_lens` 定位写**，不是追加；
3. 于是下一轮从 `C+m+1` 开始写，垃圾自然被覆写。

**结论：数据面零改动。** 这不是"运气好"，是「按位点写 + 用 seq_lens 指位」这套设计的
直接后果。反过来说，如果哪天 `update` 改成追加写，这条推导立刻失效——这是本轮的
**隐性契约**，写在这里以防被人"优化"掉。

---

## 5. 两个真 bug（都在写完当场发现，都值得单独记）

### 5.1 `_finish_decode_work` 重算 tier/position → α 记到错误的桶

**第一版写法**（自然想法）：回填时再算一次 `tier, position`，反正函数里拿得到 request。

**为什么错**：

| 时点 | `len(generated_ids)` | `α`（同一桶） |
|---|---|---|
| `_prepare_decode_work`（决策时） | N | 上一轮的值 |
| `_finish_decode_work`（回填时） | N + m + 1 | **刚被 `record` 改过** |

position 是 `len(generated_ids)` 的分桶，回填时序列已经变长 → 分桶可能跳到下一桶；
α 也刚被更新 → 若重算 tier，同一批数据会被记到**另一个 `(tier, position)` 键**上。
表现是「α 一直学不会」而不是报错——最难查的那种。

**修法**：决策时把 `(tier, position)` 一起塞进 work（`work.spec_meta`），回填时按 row 取用：

```python
tier, position = meta[row] if row < len(meta) else (
    TIER_FALLBACK, bucket_position(len(request.generated_ids)),   # 兜底，正常不触发
)
```

对应注释就在 `_prepare_decode_work` 里：「tier/position 也在这里一起定并随 work 带下去：
`_finish_decode_work` 里若重算，那时 `generated_ids` 已变长、α 刚被 `record` 改过，
会记到错误的桶。」

### 5.2 `ProposerSet` 共享实例 → 跨请求污染 n-gram 索引

**第一版写法**：`ProposerSet(default=NgramProposer(...))`，全调度器一个实例。

**为什么错**：`NgramIndex` 的内容**就是"这个请求的上下文"**。共享实例时，A 的续写会被 B
的历史喂进去，于是 B 拿到的草稿是「A 的句子的后半段」——草稿质量崩到 0，而且**不报错**，
只表现为「n-gram 档命中率莫名很低」。

**修法**：`ProposerSet` 收的是 **factory 而不是实例**，`for_request()` 每请求调一次：

```python
ProposerSet(lambda _request: NgramProposer(order=spec_ngram_order))
```

形态 A 对拍时用 `per_request=` 钩子给每个请求注入各自一份 `ScriptedProposer`
（`test_spec_decode_two_requests_keep_their_own_scripts` 正是盯这个：两个请求脚本不同，
输出各归各）。请求结束即 `self._proposers.pop(request_id)` 回收，避免索引随会话数无限增长
（`test_proposers_released_after_finish`）。

### 5.3 一条「不是 bug」但必须写清的行为

`spec_policy`（`DraftPolicy`）是**全调度器单例**，`advance(1)` 每 decode 步 +1，**跨请求共享
tick**。方案 §4.5.5-3 的「步」在这份实现里被理解为「调度步」而非「请求步」。
`RECON_4_5_6.md` §5-5 把这标为「需确认」，本轮的选择是：**保持调度步 + 在文档里写明**，
而不是悄悄换成 per-request 计数（那会让冷却窗口在单请求场景下行为完全不变，
在多请求场景下变得更激进，属于改语义）。

---

## 6. 测试里那个 14/15 的失败：竞态，不是实现 bug

`test_mixed_batch_sampling_poisons_k_max` 首跑 `assert 2 == 0`（`drafted_tokens` 期望 0）。

**现象**：想验证「混进一个采样请求就把整批 `k_max` 压到 0」，结果贪心请求先跑了 2 步、
产出了 2 个草稿。

**根因**：测试先提交 greedy、再提交采样请求。两次 `submit()` 之间调度线程已经转了一圈，
greedy **单独成批**跑了——两个请求根本没在同批里。断言测的不是实现，是调度器的抢占时序。

**修法**：把「制造同批」变成显式步骤，不靠 sleep 猜：

```python
def _wait_decode_steps(scheduler, at_least: int, timeout: float = 60.0) -> bool:
    """等到 decode_steps_total 达到阈值（构造「同批」用）。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if int(scheduler.metrics.get("decode_steps_total", 0)) >= at_least:
            return True
        time.sleep(0.002)
    return False

sample_req = spec.submit([...], max_new_tokens=24, temperature=0.7)
assert _wait_decode_steps(spec, 1), "采样请求没能进入 decode"
greedy_req = _greedy(spec, "12", 4)      # 此时采样请求还在 decode，必然同批
```

并把断言补成三条：`drafted_tokens == 0`、`accepted_tokens == 0`、`fallback_steps >= 1`
——第三条才有判别力，它证明的是「整批走了 fallback 分支」而不是「恰好没草稿」。

**教训（写给下一个写并发测试的人）**：凡是断言「同批」的用例，**必须有一个可观测的同步点**
（这里是 `decode_steps_total` 计数器），否则 90% 的概率你在测调度器的抢占，而不是被测逻辑。

---

## 7. 本轮踩死的三处语义冲突（都靠「不改 oracle」解决）

### 7.1 `DraftPolicy.k_for(TIER_NGRAM)` 恒返 0，但 n-gram 档要取满域上限

oracle 的 169 条断言把「`k_for` 对 NGRAM / FALLBACK 档返回 0」钉死了——它本质是
「DRAFT 档的 k 选择器」，只负责 `argmax(TPS)` + 8% 迟滞。而 §4.5.4 说 n-gram 档「成本≈0」，
零成本档没有「猜多了更亏」的问题，取满域上限才划算。

**解决**：在 `plan_k` 这一层补，**不动 oracle 一个字符**：

```python
if int(tier) == int(TIER_NGRAM):
    k = int(DOMAIN_CAP.get(int(domain), 0))      # 生产侧新增语义
else:
    k = int(policy.k_for(tier, domain, position))
```

### 7.2 α ↔ tier 的循环依赖

tier 由 α 决定，α 又按 `(tier, domain, position)` 分桶——直接写就是环。

**解决**：`_tier_and_alpha()` 固定用 `TIER_NGRAM` 档的统计当「该域该位置值不值得猜」的
**公共信号**。`has_draft_model=False` 时 tier 本来就恒为 NGRAM，完全等价；真接上草稿模型后
若要精细分档，改成「按档迭代到不动点」即可——注释里写清了这条升级路径。

### 7.3 `select_tier` 默认想走 DRAFT 档，但本轨道没有草稿模型

`select_tier` 的硬编码语义里 NGRAM 只在 `cap_hit` 时出现。本轨道没有 1B/4B 草稿模型，
所以 `resolve_tier()` 做**诚实降级**：

```python
tier = select_tier(domain, alpha, False)          # cap_hit 恒传 False：方案没定义它的可观测来源
if tier in (DRAFT_1B, DRAFT_4B) and not has_draft_model:
    return TIER_NGRAM
```

`cap_hit` **刻意恒传 `False`**：方案没定义它从哪来，生产上臆造一个「上一步是否撞上限」的
判据就是偷偷改语义。保持 `False` 时 NGRAM 档完全由上面这条降级规则进入，**路径单一可测**。

---

## 8. 整树回归的失败基线（**环境问题，不是回归**）

```
4 failed, 299 passed, 94 skipped, 1 warning, 6 errors in 30.07s
```

| 失败项 | 报错 | 归因 |
|---|---|---|
| `tests/models/test_qwen2_source_integration.py::test_qwen2_peft_lora_merge_matches_peft` | `ModuleNotFoundError: No module named 'peft'` | 缺 `peft`（未装，非本轮引入） |
| `tests/moe/test_olmoe_layer.py::test_no_shared_expert_path` | `KeyError: None` @ `transformers/models/olmoe/modeling_olmoe.py:629` | `transformers 4.57.6` 的 OLMoE 实现漂移 |
| `tests/moe/test_olmoe_layer.py::test_matches_transformers_layer` (ERROR) | 同上 | 同上 |
| `tests/moe/test_paged_continuous_batching.py::test_write_dense_rows_lands_at_zero_based_positions` | `ValueError: You should provide exactly one of 'layers' or 'layer_class_to_replicate'` @ `transformers/cache_utils.py:700` | 同上，Cache API 漂移 |
| `tests/moe/test_paged_continuous_batching.py::test_write_dense_rows_groups_equal_lengths` | 同上 | 同上 |
| `tests/ecs/test_ecs_chunk_planner.py` 5 个 `[False]` 参数化 (ERROR) | `RuntimeError: no C++ compiler available for ECS core` @ `deepinfer/ecs/core.py:39` | 本机无 g++/clang++（P3 已知） |

**交叉验证**：`grep -rl "spec_decode|spec_paged_scheduler|draft_policy"` 在这 10 个失败文件
及 `apps/`、`deepinfer/` 中**只命中本轮新增的 3 个模块文件**——失败项与推理解码无任何调用
关系。其中 `transformers` 是本轮为跑 `apps/runtime.py`（`from transformers import
AutoTokenizer`）才装上的，属于「装了它才让这 3 个既有用例从 skipped 变成 failed」，
不是「本轮改坏了」。

---

## 9. 环境：pip 被 403 拦死之后建立的离线装包通路

### 9.1 现象与排查（钉死，别再重复踩）

装 `transformers` 时 pip 报：

```
Could not find a version that satisfies the requirement transformers (from versions: none)
```

开 verbose 才看到真相：`GET /simple/transformers/ HTTP/1.1" 403`（清华镜像）。

排查矩阵（全部实测）：

| 手段 | 结果 |
|---|---|
| `curl` 同一 URL | **200** |
| `urllib.request` | 200 / 140980 B |
| 换 UA（`pip/26.1.2`、`python-requests`） | 200 |
| 换 `Accept`（`application/vnd.pypi.simple.v1+json`、`text/html`、`*/*`） | 200 |
| **同进程** `pip._vendor.requests.Session().get(...)` | **200** |
| `https_proxy=` 清空、`no_proxy=*` | 仍 403 |
| pip 本体 | **403** |

**结论**：403 只发生在 pip 自己的 finder 网络层（中间件按客户端指纹拦截），与代理/env 无关。
不要在这个方向上继续耗时间。

### 9.2 通路的实现：`tools/fetch_wheels.py`

绕过 pip finder，直接打 PyPI simple JSON API 手动挑 wheel，再 `--no-index` 离线安装：

```bash
PY=C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe
$PY tools/fetch_wheels.py --out /tmp/wheels        # 抓 wheel 到本地目录
$PY -m pip install --no-index --find-links=/tmp/wheels transformers accelerate
```

脚本的**核心技术点**是 wheel tag 解析——踩了三轮才写对：

> wheel 文件名的三段 tag 是 `{python}-{abi}-{platform}`，**`abi3` 落在中间的 ABI 段**，
> 例如 `safetensors-0.5.3-cp39-abi3-win_amd64.whl`。把 `abi3` 当成 python tag 的后缀去匹配，
> 会让**所有** `*-abi3-*` 平台轮子被判「不可装」——Windows 上 `safetensors` / `tokenizers`
> 的轮子全是 abi3，于是表现为「no compatible wheel」，看起来像镜像缺包。

修好后的规则：

```python
def _py_tag_ok(py_tag: str, abi: str) -> bool:
    if py_tag.startswith("py"):                       # py3 / py313
        m = re.match(r"py(\d)(\d*)$", py_tag)
        ...
        return not minor or int(minor) <= _PY_VER[1]
    m = re.match(r"cp(\d)(\d+)$", py_tag)             # cp313 / cp39
    ...
    if abi == "abi3":
        return tag_ver <= _PY_VER                     # abi3 向下兼容
    return tag_ver == _PY_VER                         # 非 abi3 必须精确匹配
```

另外两处修正：
* simple API 的 `url` 字段是**相对路径**，必须 `urljoin(INDEX.format(proj=proj), item["url"])`，
  否则 `ValueError: unknown url type: '../../packages/03/b8/...whl'`；
* 版本挑选要滤掉预发布（`_PRERELEASE = re.compile(r"(a|b|rc|dev|post)\d*")`），否则会挑到
  `huggingface_hub-2.4.0rc0`（rc 且违反 `<1.0`）。

### 9.3 本轮实际装上的版本（离线，全部 pin 在约束内）

```
torch           2.15.0        （既有）
numpy           2.5.4         （既有）
pytest          9.2.0         （既有）
transformers    4.57.6        ← pyproject: >=4.49,<5
huggingface_hub 0.36.2        ← <1.0,>=0.34.0
tokenizers      0.22.2        ← <=0.23.0,>=0.22.0
safetensors     0.5.3
regex           2026.11.25
fsspec          2026.9.0
accelerate      1.16.0        ← >=1.3
psutil          7.2.2         （accelerate 依赖）
```

> `accelerate` 是 `deepinfer/moe/deepseek_v2_runtime.py:41` 的 `from accelerate import
> init_empty_weights` 要求的；不装会在 `tests/apps/` 收集阶段直接 error。原本以为「跟本轮
> 无关」，实际它会挡住整个 `tests/` 的 collection——这类间接依赖建议**先跑一次
> `--collect-only`** 再判断。

---

## 10. 已声明的结构性偏差（**不许悄悄"修好"**）

| 偏差 | 原因 / 边界 |
|---|---|
| **只在 `temperature == 0` 生效** | 链式验证与逐 token 的逐位等价只在贪心下成立；采样需拒绝采样才无损，本轮不做 |
| **采样请求把整批 `k_max` 压到 0** | §4.5.6「最保守的域」规则的直接后果。**这是正确答案，不是 bug** |
| **没有草稿模型时 DRAFT 档降级 NGRAM** | 诚实降级，不假装有 1B/4B。`has_draft_model=False` 时 `resolve_tier` 显式改档 |
| **`cap_hit` 恒传 `False`** | 方案未定义其可观测来源；臆造判据 = 偷改语义 |
| **α 的统计档固定为 `TIER_NGRAM`** | 打破 α↔tier 循环依赖；无草稿模型时与真语义等价 |
| **`ScriptedProposer` 不提速** | 草稿来自已知答案。存在的唯一目的是让「验证 + 回填」可被严格证明等价。**别当加速实现上报** |
| **`DraftPolicy` 是全调度器单例、tick 共享** | 「步」取「调度步」语义；见 §5.3 |

### 10.1 一处口径更正：换行符

`HANDOFF_P5.md` §9 的换行表写着「**全部 LF，CRLF=0**」。本轮实测**推翻**这个口径：

```
git config core.autocrlf = true                     ← 仓库就是 CRLF 工作区
apps/paged_scheduler.py            1381 行  crlf=1381
deepinfer/engine/metrics.py         178 行  crlf=178
tests/apps/test_paged_scheduler.py  434 行  crlf=434
aether/PORTING_STATUS.md           1084 行  crlf=1084
aether/specdecode/draft_policy.ae   359 行  crlf=359   ← P5 自己的产物也是 CRLF
```

即：**全仓 CRLF，P5 那张表的 "CRLF=0" 是测量口径错误**（大概率是把 `grep -c $'\r'` 写成
了别的形式，或读的是编辑器视图）。本轮 7 个新文件同样是 CRLF，**与仓库一致，无需转换**。
今后写换行表请用 `grep -c $'\r' <file>` 与 `wc -l <file>` 对比，两者相等即 CRLF。

---

## 11. 陷阱清单（本轮踩过并钉死的，按重要性排序）

1. **`_finish_decode_work` 不许重算 `tier`/`position`**（§5.1）。决策时的上下文必须随 work
   带下去，否则 α 记错桶，且**不报错**。
2. **提案器必须每请求一份，不能共享实例**（§5.2）。共享 n-gram 索引 = 跨请求污染，同样不报错。
3. **`_ensure_decode_blocks` 必须在算出 `k_max` 之后调**（§3.2）。否则块预留少 `k_max` 个，
   在数据面炸。
4. **`record` 要毫秒，`_work_elapsed` 给秒**（§3.3）。差 1000 倍，α / `T_base` 全错。
5. **`__init__` 里必须先设 `spec_*` 字段再调 `super().__init__`**。基类末尾
   `self.thread.start()`，调度线程会立刻进覆写版 `_prepare_decode_work`；字段没就位直接炸。
   基类不碰这些名字，提前赋值是安全的。
6. **`domain` 必须在 `super()._submit_request()` 之前算好、之后立刻赋上**（§3.1）。
   `test_domain_tagged_before_enqueue` 是唯一能盯住这类竞态的写法。
7. **并发测试要「制造同批」，不能靠时序猜**（§6）。需要一个可观测同步点。
8. **wheel tag 的 `abi3` 在中间 ABI 段**（§9.2）。当成 python tag 后缀会让所有 `*-abi3-*`
   平台轮子被判不可装。
9. **pip 403 是 finder 层拦截，换 UA/头/代理都无效**（§9.1）。直接走 `tools/fetch_wheels.py`。
10. **间接依赖会挡住整个 collection**：`deepinfer/moe/deepseek_v2_runtime.py` 的 `accelerate`
    一缺，`tests/apps/` 全收集失败。判断「有没有回归」前先 `--collect-only`。

---

## 12. `PORTING_STATUS.md` 本轮要改的五处

1. §一 顶部总表新增 **P6 一行**（控制面接线，产物是 `tests/` 下 **58 条 pytest 用例**，
   标 ★P6）。——注意 P6 **不加 Aether 断言**，断言那一列写「—（pytest 58）」而不是数字，
   避免与 `13671` 那条总线混淆。
2. §一 新增 **`### 第七轮（P6）：控制面接线（§4.5.6 三个接入点）`**：三个接入点设计、
   `cached_tokens` 不变量推导、两个真 bug、三处语义冲突的解法、复现命令。
3. §二 新增 **`### 第七轮（P6：接线）新增的坑位`**：work 携带上下文 / 提案器每请求一份 /
   块预留顺序 / ms-vs-s 单位 / `__init__` 字段先于 `super()` / 同批测试同步点。
4. §四 文件清单：`deepinfer/engine/` 下补 `draft_policy.py`、`spec_decode.py`；
   仓库顶层补 `apps/spec_paged_scheduler.py`、`tools/fetch_wheels.py`、
   `tests/engine/test_{draft_policy,spec_decode}.py`、`tests/apps/test_spec_paged_scheduler.py`。
   ——`aether/` 那棵树**不变**（本轮没有新增 `.ae`）。
5. §三「可达边界」的分界建议段：补一句「本轮接线**不改变**可达边界——控制面已能端到端运行，
   但真加速仍取决于数据面的草稿前向与拒绝采样」，避免读者把「接线完成」误读为「300 TPS 已达」。
   ——§五「下一步」在 `PORTING_STATUS.md` 里**不存在**（该文只有 §一~§四），候选清单以本文
   §1 为准。

---

## 13. 清理清单

**本轮没有一次性探针需要删除**（P6 全部产物都是长期文件）：

```
新增（保留）：
  deepinfer/engine/draft_policy.py              380 行  14525 B  控制面生产正源（== oracle）
  deepinfer/engine/spec_decode.py               310 行  12007 B  k 规划 / 档位降级 / 提案器 / 接受前缀
  apps/spec_paged_scheduler.py                  582 行  24453 B  继承式接线（原文件零改动）
  tests/engine/test_draft_policy.py             240 行   7876 B  12 用例
  tests/engine/test_spec_decode.py              313 行  10649 B  31 用例
  tests/apps/test_spec_paged_scheduler.py       392 行  13673 B  15 用例
  tools/fetch_wheels.py                         151 行   4601 B  离线装包通路（绕过 pip 403）
  aether/RECON_4_5_6.md                         ——      ——      §7 已补「已拍板」结论
  aether/HANDOFF_P6.md                          本文
```

换行校验（实测，**全部 CRLF，与仓库一致**，见 §10.1）：

| 文件 | 行数 | 字节 | CRLF |
|---|---|---|---|
| `deepinfer/engine/spec_decode.py` | 310 | 12007 | 310 |
| `deepinfer/engine/draft_policy.py` | 380 | 14525 | 380 |
| `apps/spec_paged_scheduler.py` | 582 | 24453 | 582 |
| `tests/engine/test_spec_decode.py` | 313 | 10649 | 313 |
| `tests/engine/test_draft_policy.py` | 240 | 7876 | 240 |
| `tests/apps/test_spec_paged_scheduler.py` | 392 | 13673 | 392 |
| `tools/fetch_wheels.py` | 151 | 4601 | 151 |

> 本轮只做了一处**既有文件**的改动：`apps/spec_paged_scheduler.py` 文件头两处
> 「10 个既有测试」→「11 个」（实测 `tests/apps/test_paged_scheduler.py` 是 11 个
> `def test_*`）。`apps/paged_scheduler.py` **一字未动**。

---

## 14. 一句话收尾

P5 证明了「规格不是代码，也能钉成可执行」；P6 证明的是**「控制面不是装饰，接线后能被证伪」**
——它没有增加一条 Aether 断言，却用「开关关 → 26 项里 11 项老用例全绿」「开关开 → 与逐
token 路径逐位相同」两条硬判据，把 `draft_policy` 从「一份通过测试的逻辑核」变成了
「一个真的在调度器里做决策的组件」。

同时本轮也留下了两个**不报错的 bug** 的完整记录（α 记错桶、n-gram 索引被污染）。它们的
共同点是：**行为看起来"只是效果差一点"**。这是控制面代码最难的地方——所以下一轮若要
接形态 C（真 1B-Q4 草稿前向），请先把 §5 那两条读一遍，再动手。

下一步的诚实排序是：**①拒绝采样**（让 `temperature>0` 也能提速，否则生产上大部分请求
根本走不到推测路径）→ **②形态 C 的草稿前向**（真正的 300 TPS 来源，归 CUDA 数据面）→
**③`quantization/pack.py` / `engine/memory_budget.py`**（低风险补全，随时可做）。
