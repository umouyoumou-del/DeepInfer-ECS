# P8 交接文档：双分布精确拒绝采样（形态 C 的算法前置）

> **给接手者的第一句话**：这一轮**没有**做形态 C（真·草稿模型前向），因为它在本机
> **物理上装不下**——实测显存 4096 MiB，7B-Mixed 占 3012 MB、3B-W4A16 占 1970 MB，
> 合计 4982 MB。所以本轮改做形态 C 的**算法前置**：P7 §3.3 预告的「另一个函数」
> `sample_chain_two_dist`。它是纯控制面、CPU 可验，真接上草稿模型时不用返工算法。
>
> 本轮的核心不是「多了一个函数」，而是**多了一种证明方式**：对一个随便改错都不报错的
> 随机算法，`pytest` 全绿只说明「没红」。所以本轮第一次在 Python 侧引入变异检验
> （`tests/engine/mutation_check_spec_sample.py`），5 条变异 **5/5 全红**。

- 工作目录：`X:/DeepInfer-ECS`
- Python：`C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe`（CPython 3.13.14，torch 2.15.0+cpu）
- 前置：`aether/HANDOFF_P7.md`（§3.3 是本文的起点）

---

## 1. 任务看板

| Task | 内容 | 状态 | 证据 |
|---|---|---|---|
| #20 | 形态 C 可行性勘察（显存 / 词表 / 现有前向设施） | ✅ 完成 | 结论：本机**不可构建**，见 §3 |
| #21 | `spec_sample.sample_chain_two_dist` + `_pad_to` / `_common_support` | ✅ 完成 | `spec_sample.py` 442 行（+150） |
| #22 | `tests/engine/test_spec_sample.py` 补 8 条双分布用例 | ✅ 完成 | 21 → **29**；五文件 94 → **102** |
| #23 | 变异检验：证明这 8 条有判别力 | ✅ 完成 | `mutation_check_spec_sample.py`，**5/5 全红** |

**收尾数字**：

```
tests/engine/test_spec_sample.py                   → 29 passed
五个文件合跑（P7 的 5 个文件）                      → 102 passed in 30.95s
tests/engine/mutation_check_spec_sample.py         → 5/5 条变异被抓住，退出码 0
```

`102 − 94 = 8`，与新增用例数一致，**没有靠改动既有用例凑数**。

---

## 2. 为什么「另一个函数」不能靠加参数实现

两套归一化的差别只在一处，但那一处决定了整条链是否精确：

| | δ 版（P7，`sample_chain`） | 双分布版（P8，`sample_chain_two_dist`） |
|---|---|---|
| 草稿来源 | 确定性给出（n-gram / 脚本替身） | 从 q 采样（真草稿模型） |
| 到达接受判定的概率 | **恒为 1** | **q(d)** |
| 接受概率 | `p(d)` | `min(1, p(x)/q(x))` |
| 被拒后的残差 | `norm(p 去掉 d)` | `norm((p − q)⁺)` |
| 接受率语义 | `p(d)` | `1 − TVD(p, q)` |

把 δ 版的接受概率 `p(d)` 用到 q 采样的草稿上，**不报错**，只是分布悄悄偏了；反过来把
`min(1,p/q)` 用到确定性草稿上，`q = δ_d` 时等于 `min(1,1) = 1` → **全接受、零纠正**，
温度直接失效。两个方向都是静默失效，所以必须两个函数。

---

## 3. 形态 C 为什么这一轮做不了（实测，不是估计）

| 项 | 实测值 | 判断 |
|---|---|---|
| 显卡 | `NVIDIA GeForce RTX 3050 Laptop GPU`，**4096 MiB** | — |
| 7B-Mixed 权重 | 3012 MB | — |
| 3B-W4A16 权重 | 1970 MB | — |
| 合计 | **4982 MB** | **> 4096 MiB，装不下 target + draft** |
| 7B-Q4 | 3757 MB | 单独可跑，加任何草稿都超 |

顺带三条勘察结论（对将来做形态 C 有用）：

1. **词表不一致，实测存在**：目标 7B `vocab_size = 152064`，草稿 3B `151936`，差 128 行。
   所以 `_common_support` 是必需的，不是防御性代码。
2. **tokenizer 完全同源**（好消息）：两侧 `tokenizer.json`（7031645 B，
   `sha256:c0382117ea329cdf`）、`vocab.json`（2776833 B，`ca10d7e9fb3ed185`）、
   `merges.txt`（1671839 B，`599bab5407508877`）**逐字节相同** → 跨模型 token id 语义一致，
   不需要词表映射层。
3. **仓库里没有任何「第二个模型前向」的设施**：`runtime.py` 只有一个 `self.model`，
   `_forward_logits` 只有一个入口，`ProposerFactory` 只有 `Ngram` / `Scripted` / `Null`。
   `qwen2_mixed_sm86.py` 的 CPU 分层卸载（L878-931）是**权重按层 offload**，不是跑第二个模型。
   → 形态 C 不是「接线」，是新增一整套前向 + 显存调度。

> **为什么不用 CPU 跑草稿**：草稿预算实测是 **0.07 ms/步**（`DRAFT_STEP_MS`）。CPU 上跑 3B
> 前向比这慢两个数量级，省下的验证成本会被草稿成本吃掉，收益转负。所以「CPU 草稿」不是
> 退路，是陷阱。

---

## 4. 算法：为什么它是精确的

```
x ~ q
以 min(1, p(x)/q(x)) 接受 x
被拒 → 从 norm((p − q)⁺) 重采，并停止
```

一处位置的输出分布：

```
P(X = x) = q(x)·min(1, p(x)/q(x)) + P(拒绝)·(p(x) − q(x))⁺ / Σ(p − q)⁺
         = min(p(x), q(x)) + (p(x) − q(x))⁺
         = p(x)                                                          ∎
```

关键是那个**恒等式对消**：

```
P(拒绝) = 1 − Σ min(p, q)  =  Σ (p − q)⁺
```

两个式子相等，所以「拒绝概率」与「残差归一化常数」正好约掉，剩 `min(p,q) + (p−q)⁺ = p`。
写实现时这两处**必须用同一个量**（都从 `clamp(p - q, min=0)` 来），否则对消不成立——
这正是变异检验第 2 条抓的东西。

### 4.1 δ 是它的特例（这是本轮最有用的一条性质）

取 `q = δ_d`：`q(d) = 1`、`min(1, p(d)/q(d)) = p(d)`、`(p − δ_d)⁺` = 「p 把 d 置零」——
与 `sample_chain` **逐步同式**。

所以在**同一个随机源**下两者输出**逐位相同**，这是可断言的相等，不是「分布差不多」。
`test_two_dist_with_delta_draft_matches_sample_chain` 就是这条的可执行版本。

于是「保留两个函数」不再是权宜之计：它们是同一个算式的两个入口，δ 入口只是省掉了
「物化 15 万维 one-hot」和「每位置 `clamp(p - q)`」的开销。

### 4.2 词表不一致：只能补零，不能裁剪

`_common_support` 把 (q, p) 都补零到 `max(len)`。裁剪（取 `min`）会**丢掉 p 在尾部 128 个
token 上的质量**——那是真偏差。补零后「q 有质量而 p 为 0」的位置，`min(p,q) = 0`，那部分
质量自动计入拒绝概率，正是通用式要的行为。

`_pad_to` 在 `n > width` 时**抛异常**而不是静默截断：静默截断会丢质量且不报错。

---

## 5. 测试：五层判据与 8 条新用例

`test_spec_sample.py` 文件头的判据从四层扩到**五层**，第 5 层是双分布：

| # | 用例 | 判据 | 实测 |
|---|---|---|---|
| 1 | `test_two_dist_with_delta_draft_matches_sample_chain` | q = δ_d 时与 `sample_chain` 逐位相同 | 25 seed × 2 组，含强制 bonus 组 |
| 2 | `test_two_dist_output_matches_target_distribution` | 边缘 == p，且接受率 == 1−TVD | 5 万次；接受率 **0.60186**（理论 0.6）；边缘最大偏差 **0.00192**（容差 0.012，6.25× 余量） |
| 3 | `test_two_dist_rejection_lands_on_positive_part` | 被拒后落点 ~ `norm((p−q)⁺)` | 400 次里被拒 **253** 次，落点**全部**为 token 1；δ 版残差会把约 94 次错送到 token 2 |
| 4 | `test_two_dist_identical_draft_accepts_everything` | q == p → 接受率**正好** 100% | 600 次全部 `m == 1` |
| 5 | `test_two_dist_vocab_mismatch_pads_with_zeros` | q 短 / p 短两个方向 | 双向都确定性收敛到同一个 token |
| 6 | `test_two_dist_token_outside_q_support_is_never_accepted` | `q[d] == 0` → 接受概率 0 | 输出仍是 d，但 **`m` 必须为 0** |
| 7 | `test_two_dist_bonus_comes_from_target_probs` | bonus 取 target[k] 不是 draft[k] | 200 次全为 1（取错会得 0） |
| 8 | `test_two_dist_never_degrades_to_delta_when_draft_probs_run_out` | 缺 q 时停手、不补 bonus | 长度 2 / `m` 2（退化会变 3 / 3） |

第 6 条值得单独记：**输出对不代表接受对**。被拒后从残差重采，可能恰好抽回同一个 token。
`m` 是喂给 `policy.record` 的加速率分子，把纠正算成接受会让 alpha 虚高、k 被调大、
实际收益反而下降，而且全程不报错。

---

## 6. 变异检验：5/5 全红

`tests/engine/mutation_check_spec_sample.py`（思路同
`aether/specdecode/mutation_check_draft_policy.py`）：逐条注入变异 → 跑 `-k two_dist`
→ 要求 fail > 0 → 恢复并校验 sha256。

| 变异 | 结果 | 抓住它的用例 |
|---|---|---|
| 接受概率退化成 `p(d)` | **RED**（3 条） | 分布对拍 / 完全相同分布 / bonus |
| 残差退化成 `p 去掉 d` | **RED**（3 条） | 分布对拍 / 纠正分布 / q 支撑外 |
| bonus 取 `draft_probs` | **RED**（2 条） | δ 对拍 / bonus 来源 |
| 词表静默截断（`min` 而非 `max`） | **RED**（1 条） | 词表不对等 |
| 缺 q 时退化成 δ | **RED**（1 条） | 缺 q 停手 |

复现：

```bash
$PY -m pytest tests/engine/test_spec_sample.py -q          # 基线：29 passed
$PY tests/engine/mutation_check_spec_sample.py             # 5/5 被抓；退出码 0
```

> **为什么必须做这一步**：P7 §14 已经记过——「测试通过率对随机性是否正确几乎没有判别力」。
> 本轮把它变成了可执行的东西：一个改错接受概率的实现，`pytest` 仍然可能全绿，但变异检验
> 一跑就红。**变异脚本的退出码才是「断言有判别力」的证据，`pytest` 的绿只是前提。**

---

## 7. 两个坑

### 7.1 文档不能量自己（P7 已记，本轮再犯一次）

`HANDOFF_P7.md` §13 上一版记「本文 27502 B / 509 行」，自查时实测 27551 B / 514 行；改成
27551 之后再量又变了——**写数字的动作本身改变数字**。结论：**别在文档里量自己**。
本文因此不记自身尺寸，表里其他文件是别的主体，可以记。

### 7.2 变异脚本被 SIGTERM 杀掉 → 源文件留在变异体

第一版变异脚本没有备份机制。5 条变异 × 全量用例超过工具 120s 时限，进程在 **subprocess
运行期间**被 SIGTERM 杀死，`finally` 没执行，`spec_sample.py` 被留成「已变异」状态。
更糟的是**下一次运行把那个坏版本当成了 `original`**，于是「原文校验」通过、后续变异全在
错误基线上跑，越跑越歪。

现在的三层防护：
1. 先把原文落盘成 `.spec_sample.py.orig`，任何非正常退出都能从它还原；
2. 启动时若发现残留备份，**按备份当原文**并打印警告；
3. 每条变异前先校验 `SENTINELS`（6 个锚点必须在原文里各出现一次），还原后比对 sha256。

教训不在脚本里，而在方法论：**会写源文件的验证脚本，必须能在被强杀后自证基线没被污染**。

---

## 8. 复现与数字对账

```bash
cd X:/DeepInfer-ECS
PY=C:/Users/13567/.workbuddy/binaries/python/envs/default/Scripts/python.exe

$PY -m pytest tests/engine/test_spec_sample.py -q          # 29 passed
$PY -m pytest tests/engine/test_spec_decode.py \
              tests/engine/test_draft_policy.py -q        # 43 passed（P5/P6，零改动）
$PY -m pytest tests/apps/test_spec_paged_scheduler.py -q   # 19 passed（零改动）
$PY -m pytest tests/apps/test_paged_scheduler.py -q         # 11 passed（基类，零改动）
$PY -m pytest tests/engine/test_spec_sample.py tests/engine/test_spec_decode.py \
              tests/engine/test_draft_policy.py tests/apps/test_spec_paged_scheduler.py \
              tests/apps/test_paged_scheduler.py -q         # 102 passed in 30.95s
```

| 分段 | 用例数 | 变化 |
|---|---|---|
| `test_spec_sample.py` | **29** | +8（双分布） |
| `test_spec_decode.py`（P6） | 31 | 未动 |
| `test_draft_policy.py`（P6） | 12 | 未动 |
| `test_spec_paged_scheduler.py`（P6） | 19 | 未动 |
| `test_paged_scheduler.py`（基类） | 11 | 未动 |
| **合计** | **102** | +8 |

`apps/paged_scheduler.py`（1381 行 / 57393 B）**本轮一字未动**——「数据面零改动」的硬证据。

---

## 9. 剩余候选（诚实排序）

| 候选 | 依据 | 判断 | 前提 |
|---|---|---|---|
| **形态 C：真·草稿模型前向** | 方案 §4.5.1 / §4.5.7-1 | 唯一能到 300 TPS 的方向 | **先解决 4 GB 显存**：换卡 / 量化到 7B+1B / 或按层 offload 到 CPU（注意 §3 那条 0.07 ms 预算） |
| `deepinfer/quantization/pack.py` | P4 遗留 | 可行（低风险） | 67 行 / 17 个 `torch.` 节点 |
| `deepinfer/engine/memory_budget.py` | P4 遗留 | 可行 | 163 行 / 6 节点，纯整数记账 |

算法侧已经没有欠账了：真接上草稿模型时，`sample_chain_two_dist` 可直接用，只需补
「草稿模型前向 + 词表补零（`_common_support` 已备）+ 每位置分布 q 喂进来」三件事。

---

## 10. 清理清单

```
新增（保留）：
  tests/engine/mutation_check_spec_sample.py   ——           变异检验（5 条，常驻）
  aether/HANDOFF_P8.md                        本文（**不记自身尺寸**，见 §7.1）

改动（保留）：
  deepinfer/engine/spec_sample.py              442 行  21689 B   +150：sample_chain_two_dist
  tests/engine/test_spec_sample.py             567 行  24639 B   21 → 29 用例；判据四层 → 五层
  aether/HANDOFF_P7.md                         ——             顶部 P8 指针 / §3.3 指针 / §13 表修正
  aether/PORTING_STATUS.md                     ——              §一 新增第九轮 + §四 文件清单

一次性文件（已删）：
  .mutcheck_two_dist.py / .spec_sample.py.orig    ——  被 mutation_check_spec_sample.py 取代
```

`HANDOFF_P7.md` §13 那张表的「CRLF」列填的其实是行数（`spec_decode.py` 本轮未动却也标成
321，就是铁证）。实测全仓 `*.py`：**279 个纯 CRLF / 33 个纯 LF / 0 个混合**，那 33 个 LF
恰好是本项目新写的文件。`core.autocrlf = true` 会让索引统一成 LF，功能上无影响；
不改写那 33 个文件，只在 P7 §13 把事实记下来。

---

## 11. 一句话收尾

P7 证明了「采样是无损的」；P8 证明的是**「那份无损证明不依赖草稿是不是确定性给出的」**
——把 q 从 δ_d 换成任意分布，同一个恒等式仍然成立，而且取回 δ_d 时输出逐位不变。

比算法更值得带走的是方法：**对这类「改错不报错」的算法，`pytest` 绿只是必要条件**。
本轮把「断言到底有没有判别力」变成了一条可执行命令，并把它的退出码当作结论。
