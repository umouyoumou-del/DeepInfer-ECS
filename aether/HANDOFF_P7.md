# P7 交接文档：采样面（精确拒绝采样，让 `temperature > 0` 也能走推测解码）

> **给接手者的第一句话**：P5 把控制面钉成 169 条断言，P6 把控制面接进了调度器——但两条
> 合起来有一道**结构性缺口**：真实 chat 流量几乎全是 `temperature = 0.7`，而 P5/P6 对
> 任何 `temperature > 0` 的请求一律 `k = 0`。也就是说**整条推测解码链路对绝大多数生产请求
> 从未生效**，P6 那句「逐位等价」只覆盖了 `temperature = 0` 那一小撮流量。
>
> 本轮补的就是这一条：给定 target 在每个位置的采样分布 p，对确定性提案器的草稿做**精确
> 拒绝采样**，输出分布与「老老实实逐 token 采样」**逐分布相同**——不是近似，是可被统计
> 检验钉死的等式。
>
> 与前几轮最大的不同：**本轮第一次动到了「不报错的 bug」之外的东西——一个会静默制造
> 相关性的随机源 bug**（§5.1）。它不影响任何一次测试的通过与否，因为单测里每个 rng 都带
> 显式 seed；它只在生产上多 worker 时发作，而那时没有任何断言会红。
>
> 本文所有数字都是**实测值**，复现命令见 §2。

> **P8 已追加（本文数字不回改）**：`spec_sample.py` 新增 `sample_chain_two_dist`（双分布
> 版）+ 8 条用例，`test_spec_sample.py` 21 → **29**，五文件合跑 94 → **102**。
> 本文正文的 21 / 94 是「P7 定稿时」的快照，保留不改；差异与理由见 `aether/HANDOFF_P8.md`。
> §3.3 预告的那个函数已经落地，但**形态 C（真草稿模型前向）仍未开始**——P8 只补了算法侧。

- 工作目录：`X:/DeepInfer-ECS`
- Python：`C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe`（CPython 3.13.14，torch 2.15.0+cpu）
- 规格来源：`C:/Users/13567/Downloads/300tps-融合方案.md` §4.5.4 / §9
- 前置文档：`aether/HANDOFF_P6.md`（接线）、`HANDOFF_P5.md`（控制面核）

---

## 1. 任务看板

| Task | 内容 | 状态 | 证据 |
|---|---|---|---|
| #14 | `deepinfer/engine/spec_sample.py`：`filtered_probs` / `sample_chain` / 两个随机源 | ✅ 完成 | 292 行；**21 用例** |
| #15 | `spec_decode.plan_k` 加 `allow_sampling` 责任开关（默认 False，老路径零变化） | ✅ 完成 | 321 行（+11） |
| #16 | `apps/spec_paged_scheduler.py`：接 `spec_sampling` 单一构造参数，打开计划侧 + 验证侧 | ✅ 完成 | 634 行（+52） |
| #17 | 端到端：采样请求真进拒绝采样路径 / 不改贪心路径 / 分布喂入精确 / 输出不退化成确定性 | ✅ 完成 | **+4 用例**（19 total） |
| #18 | 修 `TorchRng(seed=None)` 共用固定默认种子的 bug + 补回归用例 | ✅ 完成 | §5.1；`+2 用例` |
| #19 | 全量回归 + 交接文档 + `PORTING_STATUS.md` 同步 | ✅ 完成 | **94 passed** |

**P7 收尾数字**：

```
tests/engine/test_spec_sample.py                    → 21 passed in 18.85s
tests/engine/test_draft_policy.py                   → 12 passed in  3.80s
tests/engine/test_spec_decode.py                    → 31 passed in  0.16s
tests/apps/test_spec_paged_scheduler.py             → 19 passed in 13.52s
tests/apps/test_paged_scheduler.py（基类，零改动）   → 11 passed in 12.00s
五个文件合跑                                        → 94 passed in 21.52s
```

`94 − 69(P6 基线) = 25` 条新增：`spec_sample.py` 21 条 + 调度器 4 条。
其中 2 条是 §5.1 那个 bug 的回归用例（`test_torch_rng_*`）。

### 剩余候选（未开始）

| 候选 | 依据 | 判断 | 备注 |
|---|---|---|---|
| 形态 C：真·1B-Q4 草稿模型前向 | 方案 §4.5.1 / §4.5.7-1 | **不在本轨道** | 方案 §9 划给 CUDA 数据面。本轮的 `spec_sample` 是给它留的插口，但**算法要换**（见 §3.3） |
| `deepinfer/quantization/pack.py` | P4 遗留 | 可行（低风险） | 67 行 / 17 个 `torch.` 节点，与 `gguf_table.ae` 同源思路 |
| `deepinfer/engine/memory_budget.py` | P4 遗留 | 可行 | 163 行 / 6 节点，纯整数记账 |

> **⚠ 编号消歧（必读，同 P6）**：方案 §7 自带一套 `P0–P3`（CUDA Graph → 融合反量化 →
> 三级草稿 → EP 拓扑），与本仓库按**模块批次**编的 `P0–P7` **同名不同义**。
> 本文的 `P7` 是「第八批」，内容是方案 §4.5.4 的**采样面补齐**，与 §7 的编号无关。

---

## 2. 复现命令与数字对账

```bash
cd X:/DeepInfer-ECS
PY=C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe

# 1) 采样面纯逻辑（21 条：filtered_probs 4 + sample_chain 11 + 随机源 6）
$PY -m pytest tests/engine/test_spec_sample.py -q            # 21 passed in 18.85s

# 2) 控制面（P5/P6，本轮零改动，跑一遍证明没动）
$PY -m pytest tests/engine/test_draft_policy.py tests/engine/test_spec_decode.py -q
#   -> 43 passed

# 3) 端到端（P6 的 15 条 + 本轮新增 4 条）
$PY -m pytest tests/apps/test_spec_paged_scheduler.py -q     # 19 passed in 13.52s

# 4) 基类零回归（**最容易忽略的一条**：P7 一行没动它，但它必须全绿）
$PY -m pytest tests/apps/test_paged_scheduler.py -q          # 11 passed in 12.00s

# 5) 五个文件合跑（本轮「全部」）
$PY -m pytest tests/engine/test_spec_sample.py tests/engine/test_draft_policy.py \
              tests/engine/test_spec_decode.py \
              tests/apps/test_spec_paged_scheduler.py tests/apps/test_paged_scheduler.py -q
#   -> 94 passed in 21.52s

# 6) 整树（含 §8 的环境性失败基线）
$PY -m pytest tests/ -q
#   -> 4 failed, 324 passed, 94 skipped, 1 warning, 6 errors in 36.51s
```

### 数字对账

| 分段 | 用例数 | 内容 |
|---|---|---|
| `test_spec_sample.py` | **21** | `filtered_probs` 4 + `sample_chain` 11（含 budget 参数化 4）+ 随机源 6 |
| `test_draft_policy.py`（P6） | 12 | 未动 |
| `test_spec_decode.py`（P6） | 31 | 未动（`plan_k` 新参数默认值不改变任何既有断言） |
| `test_spec_paged_scheduler.py` | **19** | P6 的 15 条 + 本轮 4 条（进拒绝路径 / 不改贪心 / 分布精确 / 非确定性） |
| `test_paged_scheduler.py`（基类） | 11 | 未动，全绿 |
| **合计** | **94** | `21 + 12 + 31 + 19 + 11` |

`sample_chain` 的 11 条分布对应：

| 判据 | 用例 |
|---|---|
| 单位置分布 == p（1e5 次逐桶对拍） | `test_sample_chain_single_position_matches_target_distribution` |
| 拒绝到 0 时边缘分布仍 == p | `test_sample_chain_reject_at_zero_still_matches_marginal` |
| 多位置 == 逐 token 串行采样 | `test_sample_chain_multi_position_matches_sequential_sampling` |
| one-hot 时与贪心路径**完全等价** | `test_sample_chain_with_one_hot_probs_equals_greedy_path` |
| `budget` 硬裁剪（n=1,2,3,5 参数化） | `test_sample_chain_never_exceeds_budget[...]` |
| 退化输入（budget=0 / 无 probs / 空 draft / probs 给少） | 4 条 |

---

## 3. 算法：为什么它是**精确**的（本轮唯一需要看懂的一节）

### 3.1 单位置

设 p 为 target 的采样分布，d 为草稿 token。本实现对**确定性提案器**（n-gram、脚本替身）
取草稿分布 q = δ_d，于是：

```
以概率 p(d) 接受 d；
否则从 norm(p 去掉 d 后剩余) 采样一个纠正 token。
```

输出分布：

```
P(X = d) = p(d)
P(X = y) = (1 − p(d)) · p(y) / (1 − p(d)) = p(y)     (y ≠ d)
```

合起来就是 p。∎

### 3.2 ⚠ 接受概率必须是 `p(d)`，**不是** `min(1, p(d)/q(d))`

这是最容易写错的一处，也是本轮花最多篇幅写进模块头 docstring 的一条。

标准推测采样的 `min(1, p/q)` 成立，前提是「**先以 q(d) 的概率抽到 d**」。而这里的 d 是
确定性给出的，**到达接受判定的概率恒为 1**，所以只有取 `p(d)` 才能让 `P(X=d) = p(d)`。
写成 `min(1, p/q)` 在 q = δ_d 下就等于 `min(1, 1) = 1`——**全部接受，零纠正，分布完全等于
草稿分布**，而且不报错。生产表现是「采样温度失效，输出越来越像 n-gram 续写」。

### 3.3 真接上 1B 草稿模型时必须换**函数**，不是加参数

草稿模型给的是真分布 q。那时正确的算法是双分布版本：

```
x ~ q;  以 min(1, p(x)/q(x)) 接受;  被拒时从 norm((p − q)⁺) 重采
```

它与 `sample_chain` 的归一化方式**不同**（残差是 `(p−q)⁺` 而非 `p` 去掉一个点）。
混用会静默有偏，所以模块头写死了：

> 「那是另一个函数，**不是给本函数加一个参数**——两者的归一化方式不同，混用会静默有偏。」

> **P8 已落地**：那个函数叫 `sample_chain_two_dist`（`spec_sample.py`，同文件 §五）。
> 本节的三条判断**全部不变**：仍是另一个函数、仍是两套归一化、δ 版 `sample_chain` 仍保留
> （它不需要物化 15 万维 one-hot）。P8 额外给了一条本节没写的性质：**取 q = δ_d 时两者在
> 同一随机源下输出逐位相同**，所以「保留两个函数」不是权宜之计，而是同一个算式的两个入口。
> 详见 `aether/HANDOFF_P8.md`。

### 3.4 多位置与 `budget`

逐位置**串行**判定：某位被拒 → 补纠正 token 并**停止**；全接受 → 补 bonus（取自第 k+1
个位置的 p）。归纳可得输出前缀与逐 token 采样逐位同分布。

因为每个已输出 token 都**条件精确**于它的真实前缀，所以在**任意位置截断**都不引入偏差——
`budget` 只损失「多产出」的机会。这就是 `max_new_tokens` 硬裁剪能安全实现的原因
（`budget` 传进 `sample_chain`，一次接受绝不越过上限）。

### 3.5 一条免费的自检：贪心是 p = one-hot(argmax) 的特例

| 情形 | 结果 |
|---|---|
| `d == argmax` → p(d) = 1 → 必接受 | 与 `accepted_and_bonus` 同 |
| `d != argmax` → p(d) = 0 → 必拒绝，残差归一化仍是 one-hot(argmax) | 纠正成 argmax，同 |

于是 `sample_chain` 在 `temperature = 0` 下与 P6 的 `accepted_and_bonus` **完全等价**，
`test_sample_chain_with_one_hot_probs_equals_greedy_path` 用穷举钉死了这条。

**⚠ 但生产路径故意分开走**：`_finish_decode_work` 里 `temperature == 0` 依旧调
`accepted_and_bonus`。贪心路径压着 P6 的 69 条断言，没有理由为了「代码更统一」去动它。

### 3.6 收益的量级（**别当成 2x 上报**）

确定性提案器下接受率 ≈ p(d)，而 p(d) 在 `top_k = 50` 的采样分布里通常只有 0.1~0.4。
又因单请求 decode 是带宽瓶颈，一次吃 k+1 个 token 的前向成本 ≈ 一次吃 1 个的成本，所以

```
每步产出期望 = 1 + Σ_{i<k} Π_{j≤i} p_i(d_i) ≈ 1 + α + α² + …
```

α = 0.2、k = 8 时约 **1.25 token/前向**。有正收益，但小。真正的量级来自两处，都不在本模块：
1B-Q4 草稿模型（q 是真分布，α 可到 0.7+）；以及从上下文抄写的负载（摘要 / RAG 抽取 /
代码改写）——那里的 p(d) 本来就高。

> 这一节存在的唯一目的是防止后人把 §3.6 的 1.25 写成「采样式推测解码提速 25%」并拿去
> 对外汇报。它只是在**同一条本来就带宽瓶颈的链路上多捞 0.25 个 token**。

---

## 4. 为什么数据面依然一行都不用改

完全沿用 P6 §4 的不变量：

```
cached_tokens == prompt_length + len(generated_ids) - 1
```

`sample_chain` 的返回值语义与 `accepted_and_bonus` **严格对齐**：`m` 是被接受的草稿数，
`tokens` 是真正 append 的序列。于是回填仍是 `cached_tokens += 1 + m`——前 `m+1` 个位置的
KV 有效，其余是被拒草稿的垃圾，下一轮 `make_views(..., seq_lens=...)` 重新指位后自然覆写。

**采样面没有引入任何新的数据面契约。** 这是本轮能只写 292 行就收工的原因，也是为什么
`apps/paged_scheduler.py`（1381 行）**一字未动**。

---

## 5. 三个 bug（一个真、一个测试写法、一个口径）

### 5.1 真 bug：`TorchRng(seed=None)` 共用 `torch.Generator` 的固定默认种子

**现象**：`test_spec_sampling_output_is_not_deterministic` 连开 20 个全新调度器（每个的
`spec_rng` 都是新 `TorchRng()`），输出**恒为同一个 token**。第一次修好 `_SamplingRuntime`
后它从恒为 `12` 变成恒为 `51`——值变了，但依然恒定。

**根因**（实测）：

```
torch.Generator('cpu').initial_seed()  →  67280421310721
```

这是**固定常数**。`torch.Generator()` 不显式取种时，每个新实例都从同一串数开始：

```
未取种 6 次 rand: 0.2672952414, 0.8725283146, 0.3352888227, 0.403015852, 0.7871196866, 0.4576045871
另一个新实例  ：  0.2672952414, 0.8725283146, ...   ← 逐位相同
```

于是「多个新实例」=「一个实例重放同一条序列」。生产上这等于**多 worker / 多进程抽出完全
相同的接受-拒绝序列与纠正 token**——比没有随机性更糟，因为它制造**跨请求相关性**，且
任何单测都不会红（单测里的 rng 都带显式 seed）。

**修法**（`spec_sample.py` L140-142）：

```python
generator = torch.Generator(device=key)
if self._seed is not None:
    generator.manual_seed(int(self._seed))
else:
    # 从操作系统熵取种——不写这句，各实例会共用默认种子。
    generator.seed()
```

`generator.seed()` 之后 `initial_seed()` 变成 `792577762434300`（实测），序列才真正独立。

**回归用例**（两条，缺一不可）：

| 用例 | 判据 |
|---|---|
| `test_torch_rng_without_seed_differs_across_instances` | 两个 `TorchRng()` 各连抽 8 个 `uniform()`，必须至少有一对不同 |
| `test_torch_rng_with_explicit_seed_reproduces` | 两个 `TorchRng(seed=7)` 必须逐位相同（防「修 bug 时把可复现性弄丢」） |

**做了变异测试确认能抓住**：把 `generator.seed()` 换成 `pass` 后该用例变红，失败信息是
两个实例吐出**完全相同**的 8 值序列。改回来后全绿。

### 5.2 测试写法 bug：`[TorchRng().uniform() for _ in range(8)]` 是 8 次首抽

第一版回归用例写成上面那样，断言逻辑没错（仍能抓到 §5.1），但失败信息吐的是
`[0.267295241355896] × 8`——看起来像「单实例不推进」，会把人带偏。

事实是 `torch.rand((), generator=g)` **正常推进**（`manual_seed(123)` 下连抽是
0.296 / 0.517 / 0.252 / 0.689 / 0.074 / 0.867，实测），`torch.rand((1,))` 序列完全一致。
问题在列表推导每次都**新建** `TorchRng()`，所以 8 个值都是「新实例的首抽」。

**修法**：每侧一个实例、连抽 8 次。

```python
rng_a, rng_b = TorchRng(), TorchRng()
first = [rng_a.uniform() for _ in range(draws)]
second = [rng_b.uniform() for _ in range(draws)]
```

教训：**构造证据的代码本身也会说谎**。一个能变红的用例不等于它红得对——必须读它吐的
失败信息，确认它红在你要红的地方。

### 5.3 口径 bug：两处「约 20 nats / 0.3 左右」是估的，实测不是这个数

`test_spec_paged_scheduler.py` 里两处 docstring 原写着「logit 间距约 20 nats」「T=8 时
top-1 的概率才降到 0.3 左右」「第 0 个 token 才能散到约 40 个取值上」。本轮用 `_LogitProbe`
实测（前缀 `[1, 2]` 之后的位置）：

| 量 | 原稿 | 实测 |
|---|---|---|
| logit top1−top2 间距 | 「约 20 nats」 | **23.34 nats**（logit 范围 −12.8 .. 36.3） |
| T ≤ 2 的支撑集 | 未写 | **1**（p(top1) = 1.0000，拒绝采样退化成贪心） |
| T = 4 的支撑集 / p(top1) | 未写 | **7** / 0.978 |
| T = 8 的 p(top1) | 「0.3 左右」 | **0.511**（64 个 token 全进支撑集） |
| 20 次抽样的不同取值数 | 「约 40 个」 | **均值 9.8**（500 次重抽范围 3..15） |

已全部改成实测值。顺带算出那条「至少 2 个不同取值」断言的**安全边际**：退化到 1 个要求
20 抽全同，概率约 `0.511²⁰ ≈ 1e-6`——所以它不是一条会随机红的 flaky 用例。

> 「散到约 40 个取值」这个数大概是当初把「支撑集大小 64」记成了「抽样出现的取值数」。
> 支撑集大小和样本里出现的不同取值数是两个量：前者是分布的属性，后者还受 n 限制。

---

## 6. 测试台的四道畸变（写并发/统计类用例前必须先读这节）

`tests/apps/` 的 `_Runtime` 是**随机初始化**的微型 Qwen2（2 层 / hidden 32 / `vocab_size=64`
/ `eos_token_id=63`，`torch.manual_seed(20261027)`）。它有几个性质会让统计类断言失真：

### 6.1 logit 极陡 → 低温下 p 退化成 one-hot

见 §5.3。T ≤ 2 时支撑集只有 1 个 token，此时「拒绝采样」与「argmax」**行为完全一致**，
写任何关于采样分布的断言都是空测。要看到散布必须 T ≥ 4，实际用 T = 8。

### 6.2 对前缀 `[1, 2, 12]` 自强化

基类 `_Runtime._sample` 恒 argmax，prefill 出的第 0 个 token 固定是 `12`；而模型对
`[1, 2, 12]` 的分布几乎全压在 `12` 上，于是第 1 个 token 又被钉死。

**绕法**：`_SamplingRuntime` 让 `_sample`（含 prefill 那次）真按 `filtered_probs` 抽。
分布口径与生产侧同一份函数，不另造。

### 6.3 直方图对拍在此测试台**不可行**（实测）

想把「spec 采样」与「honest 逐 token 采样」的直方图对拍，需要两条链路的输出可比。实测：

```
TVD(base, base)  n=64 时噪声底 = 0.5     ← 两条**同分布**的 honest 路径互相比就有 0.5
TVD(base, spec)  n=64           = 0.672
```

桶跨约 40 个 token、n 只有 64，噪声底比任何有意义的阈值都大。继续加 n 也不划算（要几千次
调度器启停）。**结论：这种测试只会随机红绿，不写。**

### 6.4 替代方案：把证明**拆开**

`sample_chain` 给定 p 时精确，由 `tests/engine/test_spec_sample.py` 的 1e5 次逐桶对拍钉死
（纯 CPU、纯函数、零调度器开销）。剩下只需证明「调度器喂进去的 p 确实是 target 的 p」——
这就是 `test_spec_sampling_feeds_exact_target_distribution`：用 `_LogitProbe` 跑一次贪心拿到
基线在逻辑位置 1 看到的 logits，算 `expected = filtered_probs(...)`；再 monkeypatch
`spec_sched_module.filtered_probs` 抓第一次调用，断言 `allclose(captured[0], expected, atol=1e-5)`。

两条合起来 = 端到端等价，且两条都**确定性**。

> 这个取舍是本轮方法论上最值得带走的一条：**当端到端统计检验的噪声底高于信号时，不要调
> 阈值，把命题拆成两半各自确定性验证。**

### 6.5 α 位置桶塌陷 → 「多个采样请求共用一个调度器」只有第一个真走 `sample_chain`

α 落在「已生成长度」的位置桶里。第一个请求跑完后桶 0 的 α ≈ 0，`resolve_tier` 把后续请求
降到 FALLBACK（k = 0）。所以任何「跑 N 次、统计 N 次采样步数」的用例都会看到 `sampled_steps`
远小于 N——**这不是 bug**，是 α 在学习。

**绕法**：每个观测点用一个**全新调度器**（`test_spec_sampling_output_is_not_deterministic`
就是 20 轮 × 20 个调度器）。

---

## 7. `spec_sampling` 为什么是**一个**构造参数，而不是两个

| 若拆成两个开关 | 后果 |
|---|---|
| 只开计划侧（`allow_sampling=True`，验证仍 argmax） | 草稿被放行且 k > 0，但验证拿 argmax 比对 → 输出分布有偏，**不报错** |
| 只开验证侧（走 `sample_chain`，但 `plan_k` 仍返 0） | 永远 k = 0，`sample_chain` 只拿空 draft，退化成逐 token——**静默无效** |

两种都是「看起来配好了，实际不对」。所以生产入口只有一个 `spec_sampling`，计划侧与验证侧
读**同一个字段**（`plan_k(..., allow_sampling=self.spec_sampling)` 与
`if self.spec_sampling and temperature > 0.0` 两处）。

`plan_k` 的 `allow_sampling` 默认值必须保持 **False**：它是「责任开关」——置 True 等价于
向该函数**声明**「调用方已做精确拒绝采样」。默认 True 会让不加思索的调用方静默有偏。

---

## 8. 整树回归的失败基线（**环境问题，不是回归**）

```
P6 基线：4 failed, 299 passed, 94 skipped, 1 warning, 6 errors in 30.07s
P7 现状：4 failed, 324 passed, 94 skipped, 1 warning, 6 errors in 36.51s
```

`324 − 299 = 25`，与本轮新增用例数**逐数吻合**。失败项与 P6 基线**逐条同名**：

| 失败项 | 归因 |
|---|---|
| `tests/models/test_qwen2_source_integration.py::test_qwen2_peft_lora_merge_matches_peft` | 缺 `peft` |
| `tests/moe/test_olmoe_layer.py::test_no_shared_expert_path` | `transformers 4.57.6` 的 OLMoE 实现漂移（`KeyError: None`） |
| `tests/moe/test_olmoe_layer.py::test_matches_transformers_layer`（ERROR） | 同上 |
| `tests/moe/test_paged_continuous_batching.py::test_write_dense_rows_lands_at_zero_based_positions` | Cache API 漂移 |
| `tests/moe/test_paged_continuous_batching.py::test_write_dense_rows_groups_equal_lengths` | 同上 |
| `tests/ecs/test_ecs_chunk_planner.py` 5 条 `[False]` 参数化（ERROR） | 本机无 C++ 编译器 |

即 `4 failed + 6 errors` 一个未增、一个未减。交叉验证方式不变：这些文件与
`spec_sample` / `spec_decode` / `spec_paged_scheduler` / `draft_policy` **无任何调用关系**。

---

## 9. 环境

与 P6 完全一致（`torch 2.15.0+cpu` / `transformers 4.57.6` / `pytest 9.2.0` /
`core.autocrlf = true` → 全仓 CRLF）。本轮**没有装任何新包**，也没有新增探针脚本。

`TorchRng` 的 CUDA 分支有一处**未在本机验证**的行为：`torch.Generator(device="cuda")`
的 `seed()` 语义与 CPU 相同（都从熵取种），但本机无 GPU，**这条只在代码层面成立**。
接 CUDA 时请先跑一遍 §5.1 那两条回归用例的 GPU 版。

---

## 10. 已声明的结构性偏差（**不许悄悄"修好"**）

| 偏差 | 原因 / 边界 |
|---|---|
| **`sample_chain` 只支持确定性提案器**（q = δ_d） | 双分布版本是另一个函数（§3.3）。给本函数加参数会静默有偏 |
| **`spec_sampling` 默认 False** | 默认开会让所有既有链路无声改道；且「责任开关」语义要求显式声明 |
| **贪心路径仍走 `accepted_and_bonus`** | 逻辑上与 `sample_chain` 等价，但压着 P6 的 69 条断言，无必要不动（§3.5） |
| **`filtered_probs` 是 `runtime._sample` 的第二份实现** | 拒绝采样需要整条分布，`_sample` 只给一个数。两份等价性由 `test_filtered_probs_matches_runtime_sample_empirical` 守（逐位置比对 top_k / top_p 保留集合与数值）。**改任一份都必须同时改另一份** |
| **`SeededRng` 只给测试用** | `categorical` 会 `tolist()` 整个分布，词表 15 万时是 O(V) 的 Python 循环 |
| **多线程下 `spec_rng` 不保证可复现顺序** | 只被调度线程使用，故不加锁；复现性承诺只到「单线程单实例」 |

### 10.1 一处口径更正（P7 起生效）

`HANDOFF_P6.md` §1 的候选表把「拒绝采样」写成「属数据面」。**这个归类不准确**：
拒绝采样是**纯控制面算法**（给定 p 与草稿做判定），本轮 292 行里没有一行 kernel。
真正属数据面的是「让 1B 草稿模型的前向跑起来」（形态 C）。§9 的划界原文是
「反量化 kernel、MLA 算子、all-to-all 打包」留 CUDA——拒绝采样不在其列。

---

## 11. 陷阱清单（本轮踩过并钉死的，按重要性排序）

1. **`min(1, p/q)` 在确定性提案器下等于「全接受」**（§3.2）。零纠正、不报错、采样温度失效。
2. **`torch.Generator()` 的默认种子是固定常数 67280421310721**（§5.1）。`seed=None` 必须
   显式 `generator.seed()`，否则多实例共用同一串数。**这类 bug 任何单测都不会红**。
3. **能变红的用例不等于红得对**（§5.2）。必须读失败信息，确认它红在你以为的地方。
4. **端到端统计检验的噪声底高于信号时，拆命题，别调阈值**（§6.3 / §6.4）。
5. **`spec_sampling` 不许拆成两个开关**（§7）。只开一半的两种形式都是静默错误。
6. **统计类用例必须每个观测点一个新调度器**（§6.5）。否则 α 桶塌陷把后续请求降到 FALLBACK。
7. **低温下 p 退化成 one-hot，采样断言变空测**（§6.1）。这个测试台要 T ≥ 4。
8. **`torch.rand(())` 与 `torch.rand((1,))` 推进同一状态、序列相同**（§5.2）。0 维不特殊。
9. **`budget` 截断 Loss-free，但只在「逐位置串行」时成立**（§3.4）。若改成并行采样就失效。
10. **`_accept_token` 会把 eos 也 append 进 `generated_ids`**（`apps/paged_scheduler.py`
    L432-448），所以「第一个 decode token 是 eos」会得到长度 2 的序列，
    `generated_ids[1] == 63` 是合法样本。写断言时别假设「非 eos」。

---

## 12. `PORTING_STATUS.md` 本轮要改的五处

1. §一 顶部总表新增 **P8 一行**（采样面，不加 Aether 断言，断言列写「—（pytest 25）」）。
2. §一 新增 **`### 第八轮（P7）：采样面——精确拒绝采样`**：算法与证明、责任开关、
   `TorchRng` 默认种子 bug、测试台的统计不可行性与分解证明、复现命令。
3. §二 新增 **`### 第八轮（P7：采样面）新增的坑位`**：`p(d)` vs `min(1,p/q)` /
   Generator 默认种子 / 单参数而非双开关 / 每个观测点一个新调度器 / 低温空测 / 拆命题。
4. §四 文件清单：`deepinfer/engine/` 下补 `spec_sample.py`；
   `tests/engine/` 下补 `test_spec_sample.py`。`aether/` 那棵树**不变**（本轮没有 `.ae`）。
5. §三「可达边界」：补一句「采样面补齐后，`temperature>0` 的流量才第一次进入推测路径；
   但确定性提案器下收益只有 ≈1.25 token/前向，**300 TPS 仍取决于形态 C**」。

---

## 13. 清理清单

**本轮没有一次性探针需要删除**（全部产物都是长期文件）：

```
新增（保留）：
  deepinfer/engine/spec_sample.py            292 行  14051 B  采样面（拒绝采样 + 两个随机源）
  tests/engine/test_spec_sample.py           328 行  13248 B  21 用例

改动（保留）：
  deepinfer/engine/spec_decode.py            321 行（+11）    plan_k 加 allow_sampling
  apps/spec_paged_scheduler.py               634 行（+52）    spec_sampling / spec_rng / 采样分支
  tests/apps/test_spec_paged_scheduler.py    631 行（+239）   4 新用例 + 2 测试替身 + 口径校正
  aether/PORTING_STATUS.md                   ——              §12 五处（+22 行 → 1300 行）
  aether/HANDOFF_P7.md                       本文（**不记自身尺寸**，见下注）
```

换行校验（实测。**修正**：上一版这张表的「CRLF」列填的其实是行数——见下方注）：

| 文件 | 行数 | 字节 | CRLF |
|---|---|---|---|
| `deepinfer/engine/spec_sample.py` | 442 | 21689 | 0（纯 LF） |
| `deepinfer/engine/spec_decode.py` | 321 | 12970 | 0（纯 LF） |
| `apps/spec_paged_scheduler.py` | 634 | 27326 | 0（纯 LF） |
| `tests/engine/test_spec_sample.py` | 567 | 24639 | 0（纯 LF） |
| `tests/apps/test_spec_paged_scheduler.py` | 631 | 24579 | 0（纯 LF） |

（行数/字节两列已按 P8 收尾时更新，CRLF 列见下注。）

> **⚠ 这张表原来的「CRLF」列是错的**：上一版写「292 / 321 / 634 / 328 / 631，全部 CRLF，
> 与仓库一致」，但那些数正好等于行数——是「数了 `\n` 却把列名写成 CRLF」。判据很简单：
> `spec_decode.py` 本轮**一字未动**，两版之间不可能换换行风格，而它现在是纯 LF。
> 实测全仓 `*.py`：**279 个纯 CRLF / 33 个纯 LF / 0 个混合**，那 33 个 LF 恰好是本项目新写的
> 文件（`aether/` 全部 + P5~P8 的五个 Python 文件）。所以「与仓库一致」这句不成立，
> 真实情况是**本项目作者写的文件统一 LF，仓库原有文件统一 CRLF**，两者并存。
> 因为 `git config core.autocrlf = true`，提交进索引时都会被归一成 LF，功能上无影响；
> 这里不改写那 33 个文件（改了只会让 `git add` 后的 diff 变得难读），只把事实记下来。

> `apps/paged_scheduler.py`（1381 行 / 57393 B）**本轮一字未动**——这是「数据面零改动」
> 这句话的硬证据。

> **为什么 `HANDOFF_P7.md` 自己不记尺寸**：这是**自指**。写「本文 27551 B / 514 行」这个动作本身
> 就会改变这两个数，所以它们只要落笔就立刻过期——上一版记的是 `27502 B / 509 行`，§13 自查时
> 实测已经是 `27551 B / 514 行`。**别在文档里量自己**。表里其他五个文件是别的主体，可以记。
> 它们的数值本身就是「本轮定稿时」的快照，改别的文件时记得回来更新。

---

## 14. 一句话收尾

P6 证明了「控制面接线后能被证伪」；P7 证明的是**「那条等价关系不是贪心路径的私有特权」**
——`temperature > 0` 也能无损走推测，而且「无损」是可被 1e5 次逐桶对拍钉死的等式，不是
「看起来分布差不多」。

同时本轮留下了一条比算法更值得记住的教训：**`TorchRng` 那个 bug 的影响范围与测试通过率
完全正交**。所有单测都带显式 seed，所以 94 条里没有一条会因为它变红；它只在生产上多
worker 时把「随机」变成「相关」。这提醒一件事——**测试通过率对「随机性是否正确」几乎没有
判别力**，这类东西只能靠「显式检查两个新实例是否同序」这种非直觉的断言去守。

下一步的诚实排序是：**①形态 C 的草稿前向**（真正的 300 TPS 来源，归 CUDA 数据面，
注意 §3.3 要换算法而不是加参数）→ **②`quantization/pack.py` / `engine/memory_budget.py`**
（低风险补全，随时可做）。
