"""推测解码的**控制面**：草稿提案器 + 链式贪心验证（方案 §4.5.4 / §4.5.6）。

分层（方案 §9 划界，别越界）：

- **控制面（本模块）**：谁出草稿、出多长、接受前缀怎么比对、α 怎么回填。
  纯 Python 整数/列表运算，不碰张量。
- **数据面（`apps/spec_paged_scheduler.py`）**：一次前向验证 k+1 个 token、
  KV 写入与自动截断。留 torch。

本模块自身不 `import torch`，但通过包内相对导入会触发
``deepinfer.engine.__init__``（它导入 kv_cache，间接要 torch）。因此它只能在
**已经加载了 torch 的进程**里使用——调度器满足这一前提。若要在无 torch 环境
做单测，请用 ``importlib`` 直接按文件路径加载（见 ``tests/engine/test_spec_decode.py``）。

════════════════════════════════════════════════════════════════════
一、为什么只支持贪心（temperature == 0）
════════════════════════════════════════════════════════════════════

链式验证与逐 token 解码的**逐位等价**只在贪心下成立：

    喂 [t_last, d0, d1, …, d_{k-1}] 一次前向
    logits[i] 就是「target 见到 t_last..d_{i-1} 之后」的下一步分布

于是逐位 argmax 比对，接受前 m 个、第 m 位改用 target 自己的 argmax——这与
老老实实跑 m+1 次逐 token 前向得到的结果**一字不差**。

``temperature > 0`` 时要做到无损，必须做拒绝采样（rejection sampling）修正分布，
否则采样分布有偏。P7 起这件事由 ``deepinfer/engine/spec_sample.py`` 承担：

    确定性提案器（q = δ_d）下，接受概率取 p(d)、被拒时从 norm(p 去掉 d) 重采，
    输出分布与逐 token 采样**逐分布相同**（证明见该模块 §一）。

因此 ``plan_k`` 多了一个 ``allow_sampling`` 开关：默认 **False**，保持 P5/P6 的
「采样请求一律 k = 0」；只有调用方**确实接上了精确拒绝采样**时才可置 True
（生产侧的入口是 ``SpecPagedBatchScheduler(spec_sampling=True)``，它同时保证
``_finish_decode_work`` 走 ``sample_chain`` 而不是 argmax 比对）。
**两个开关必须成对使用**——只开一个会静默让采样分布有偏。

════════════════════════════════════════════════════════════════════
二、接受的记账（与调度器的 cached_tokens 不变量对齐）
════════════════════════════════════════════════════════════════════

调度器的既有不变量：

    cached_tokens == prompt_length + len(generated_ids) - 1
    （即「generated_ids 最后一个 token 的 KV 还没写」）

推测解码喂 C..C+k 共 k+1 个位置、接受 m 个之后：

    len(generated_ids) 增加 m+1
    cached_tokens 增加 m+1  → 与 KV 实际有效写入量逐位吻合

位置 C+m+1 .. C+k 写进去的是被拒草稿的垃圾 KV，下一轮 ``make_views`` 会用新的
``seq_lens = cached_tokens`` 重新指位，写入自然从 C+m+1 开始覆写——**不需要显式
清理**，这正是「数据面零改动」能成立的原因。
"""

from __future__ import annotations

from typing import Callable, Iterable, Protocol, Sequence, runtime_checkable

from deepinfer.engine.draft_policy import (
    DOMAIN_CAP,
    DOMAIN_GENERAL,
    TIER_DRAFT_1B,
    TIER_DRAFT_4B,
    TIER_NGRAM,
    DraftPolicy,
    NgramIndex,
    batch_k,
    select_tier,
)

# ------------------------------------------------------------------ 接受前缀比对


def match_prefix(draft: Sequence[int], picks: Sequence[int]) -> int:
    """返回 ``draft`` 与 ``picks`` 从头开始逐位相同的长度 m。

    调用方据此 acept ``draft[:m]``，第 m 位改用 ``picks[m]``（拒绝时是 target 的
    纠正、全接受时是 bonus token）。因此 ``picks`` 必须比 ``draft`` 至少多一位；
    不足时本函数只比对到两者较短的长度，调用方需自行处理 bonus 缺失。
    """
    n = len(draft) if len(draft) < len(picks) else len(picks)
    i = 0
    while i < n and draft[i] == picks[i]:
        i += 1
    return i


# ------------------------------------------------------------------ k 的规划


def plan_k(
    policy: DraftPolicy,
    *,
    tier: int,
    domain: int,
    position: int,
    temperature: float,
    remaining: int,
    allow_sampling: bool = False,
) -> int:
    """单个请求本周期的草稿长度 k（0 表示不猜）。

    ``remaining`` 是该请求**还能生成**多少个 token（``max_new_tokens`` 减去已生成）。
    三个硬约束按顺序生效：

    1. ``temperature > 0`` 且未开 ``allow_sampling`` → 0（见模块头 §一）；
    2. ``remaining < 2`` → 0（猜 k 个至少要产出 2 个才可能划算）；
    3. 策略给的 k 不能超过 ``remaining - 1``（留 1 个位置给必然产出的那个 token，
       否则一次接受就会越过 ``max_new_tokens``）。

    ⚠ NGRAM 档的 k 在这里补，不来自 ``policy.k_for``：

    ``DraftPolicy.k_for`` 对 ``TIER_NGRAM`` / ``TIER_FALLBACK`` **恒定返回 0**——它是
    「DRAFT 档的 k 选择器」，只负责 argmax(TPS) + 8% 迟滞，NGRAM 档不归它管（oracle
    里 169 条断言把这个行为钉死了，不能改）。但 §4.5.4 说 n-gram 档「成本≈0」，
    零成本档没有「猜多了更亏」的问题，取满域上限才划算。所以这一层补上：

        tier == NGRAM → k = DOMAIN_CAP[domain]

    ⚠ ``allow_sampling`` 是**责任开关**，不是性能旋钮：置 True 等于向本函数声明
    「调用方已用 ``spec_sample.sample_chain`` 做精确拒绝采样」。若只在计划侧打开、
    验证侧仍拿 argmax 比对，采样分布就有偏且**不会报错**——故默认值必须是 False，
    且生产入口 ``SpecPagedBatchScheduler(spec_sampling=True)`` 把两个开关写在同一个
    构造参数里，从结构上杜绝只开一半。

    这是生产侧新增的语义，不改动 oracle 的任何既有行为。
    """
    if temperature > 0.0 and not allow_sampling:
        return 0
    if remaining < 2:
        return 0
    if int(tier) == int(TIER_NGRAM):
        k = int(DOMAIN_CAP.get(int(domain), 0))
    else:
        k = int(policy.k_for(tier, domain, position))
    if k <= 0:
        return 0
    cap = remaining - 1
    if k > cap:
        k = cap
    return k if k > 0 else 0


def resolve_tier(
    domain: int, alpha: float, *, has_draft_model: bool
) -> int:
    """把 §4.5.4 的档位判定，按「本机有没有 1B/4B 草稿模型」做能力降级。

    ``select_tier`` 的硬编码语义里，NGRAM 只在 ``cap_hit`` 时出现，默认想走的是
    ``DRAFT_1B`` / ``DRAFT_4B``。但本轨道**没有**草稿小模型，所以：

        判定为 DRAFT_1B / DRAFT_4B 且没有草稿模型 → 降级到 NGRAM。

    这是诚实降级，不是假装有模型。等真接上 1B-Q4 再把 ``has_draft_model`` 打开。

    另注：``cap_hit`` 恒传 ``False``。方案没定义它的可观测来源；生产上若臆造一个
    「上一步是否撞上限」的判据，等于偷偷改语义。保持 False 时，NGRAM 档完全由上面
    这条降级规则进入，路径单一可测。
    """
    tier = int(select_tier(int(domain), float(alpha), False))
    if tier in (TIER_DRAFT_1B, TIER_DRAFT_4B) and not has_draft_model:
        return TIER_NGRAM
    return tier


def plan_batch_km1(ks: Sequence[int]) -> int:
    """batch 级 ``k_max``。

    直接复用 §4.5.6 的硬规矩：``k_max`` 由 batch 内**最保守**的请求决定
    （混进一个数学请求就把上限压到 3；混进一个 temperature>0 的请求就压到 0）。
    别名一层是为了让调度器读起来像方案原文，而不是像在调一个通用工具函数。
    """
    return int(batch_k(list(ks)))


# ------------------------------------------------------------------ 提案器


@runtime_checkable
class DraftProposer(Protocol):
    """草稿源。``propose`` 返回**至多** k 个 token，短了不算错。"""

    name: str

    def propose(self, history: Sequence[int], k: int) -> list[int]:
        ...


class NullProposer:
    """恒不猜。用作 NGRAM 索引还没热起来时的兜底。"""

    name = "null"

    def propose(self, history: Sequence[int], k: int) -> list[int]:
        return []


class NgramProposer:
    """形态 B：上下文 n-gram 续写（零显存/零带宽，方案 §4.5.4 第一档）。

    先 ``observe`` 喂历史（prompt + 已生成），再 ``propose`` 查最长后缀。
    索引容量由 ``order`` 决定；不做淘汰，交给调用方按请求生命周期整体丢弃。
    """

    name = "ngram"

    def __init__(self, order: int = 3) -> None:
        self.order = int(order)
        self._index = NgramIndex(order=self.order)

    def observe(self, tokens: Iterable[int]) -> None:
        self._index.add(list(tokens))

    def propose(self, history: Sequence[int], k: int) -> list[int]:
        if k <= 0:
            return []
        return self._index.propose(list(history), int(k))


class ScriptedProposer:
    """形态 A 的**对拍替身**：按预设真值原样吐草稿。

    ``script[i]`` 是「第 i 个将要生成的 token」，即逐 token 解码本来会得到的那个。
    于是验证链应当 **100% 接受**，一次前向产出 ``k+1`` 个 token 且与逐 token 路径
    逐位相同——这就是「接线正确」的硬判据。

    它**不产生任何加速**（草稿来自已知答案，真实场景拿不到）。存在的唯一目的是让
    「验证 + 回填」这条链路可以被严格证明等价。别把它当成加速实现上报。
    """

    name = "scripted"

    def __init__(self, script: Sequence[int]) -> None:
        self._script = [int(t) for t in script]

    def propose(self, history: Sequence[int], k: int) -> list[int]:
        if k <= 0:
            return []
        start = len(history)
        return self._script[start : start + k]


class ProposerSet:
    """按请求产出提案器；``default_factory`` **每请求调用一次**。

    为什么是 factory 而不是共享实例：n-gram 索引的内容就是「这个请求的上下文」，
    跨请求共享会让 A 的续写被 B 的历史污染，猜出来的 token 与 A 无关。所以每个
    请求各自一份。

    形态 A 对拍时用 ``per_request`` 注入「每个请求一份真值脚本」；形态 B 全走
    ``default_factory``（每请求 new 一个 ``NgramProposer``）。
    """

    def __init__(
        self,
        default_factory: Callable[[object], DraftProposer],
        *,
        per_request: Callable[[object], DraftProposer | None] | None = None,
    ) -> None:
        self._default_factory = default_factory
        self._per_request = per_request

    def for_request(self, request: object) -> DraftProposer:
        if self._per_request is not None:
            picked = self._per_request(request)
            if picked is not None:
                return picked
        return self._default_factory(request)


# ------------------------------------------------------------------ 回填


def accepted_and_bonus(
    draft: Sequence[int],
    picks: Sequence[int],
    *,
    budget: int,
) -> tuple[list[int], int]:
    """算出本周期真正要 append 的 token 序列，以及接受的草稿数 m。

    ``picks[i]`` 是 target 在第 i 个位置的 argmax（``picks`` 应比 ``draft`` 多一位
    作为 bonus）。返回 ``(tokens, m)``：

    - ``tokens == draft[:m] + [picks[m]]``
    - ``m`` 用于回填 ``policy.record(..., accepted=m, drafted=len(draft), ...)``

    ``budget`` 是剩余可生成数，硬裁剪：一次接受绝不越过 ``max_new_tokens``。
    这也让「批内某个请求快结束」不会产出多余的 token。
    """
    if budget <= 0:
        return [], 0
    if not picks:
        return [], 0
    m = match_prefix(draft, picks)
    # 至少要放 1 个 token（第 m 位那个）；能放几个草稿由 budget-1 决定。
    keep = budget - 1
    if m > keep:
        m = keep
    tokens = list(draft[:m])
    tokens.append(int(picks[m]))
    return tokens, m


__all__ = [
    "match_prefix",
    "plan_k",
    "resolve_tier",
    "plan_batch_km1",
    "DraftProposer",
    "NullProposer",
    "NgramProposer",
    "ScriptedProposer",
    "ProposerSet",
    "accepted_and_bonus",
    "DOMAIN_CAP",
    "DOMAIN_GENERAL",
]
