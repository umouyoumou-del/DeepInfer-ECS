"""DSpark 三级草稿的**门控策略**（控制面）：α 在线估计、k 自适应、域上限、
冷却状态机、n-gram 索引。对应《单用户 300 TPS 融合方案》§4.5.2 / §4.5.4 / §4.5.5。

本模块是**生产**版本，供 ``apps/paged_scheduler.py`` 的推测解码接线（§4.5.6）直接 import。
它是纯 Python，**不 import torch**（与 ``deepinfer/__init__.py`` 的禁令一致），
只在 CPU 上做整数/浮点记账，不碰任何张量或 CUDA。

════════════════════════════════════════════════════════════════════════
与 ``aether/oracle_draft_policy.py`` 的关系（重要，别改错）
════════════════════════════════════════════════════════════════════════

``aether/oracle_draft_policy.py`` 是**可执行规格**：它生成 Aether 侧
``specdecode/expected_draft_policy.json`` 基准，那里有 169 条 Aether 断言逐条钉死它。
本模块是这套规格在**生产 Python** 里的搬运，逻辑必须与之**逐函数等价**。

刻意**不**让本模块去 import oracle：规格（oracle）若反过来依赖生产代码，就失去了「独立
基准」的意义。两者靠 ``tests/engine/test_draft_policy.py`` 的**逐函数对拍**来防漂移：
任何一边改了而另一边没跟上，对拍测试立即失败。

本模块相对于 oracle 的**唯一**增补是几个给调度器用的辅助函数（``bucket_position``、
``TIER_*`` 常量别名），它们不改变上述核心行为。

════════════════════════════════════════════════════════════════════════
一、T_step 的闭式（方案正文没写，由 oracle 反解并逐格验算通过）
════════════════════════════════════════════════════════════════════════

    T_step(k) = BASE_STEP_MS · (1 + VERIFY_GROWTH·k) + DRAFT_STEP_MS · k
              = 4.5 · (1 + 0.06·k) + 0.07·k

第二项 0.07 正是 §4.5.1 表里「1B-Q4 / 0.5 GB → 0.07 ms」那一格，两个常数在文档内部自洽。
用它对 §4.5.2 三列共 18 格逐格验算全部命中（见 oracle 的 ``_doc_table_selfcheck``）。
"""

from __future__ import annotations

from enum import IntEnum

# ------------------------------------------------------------------ 常量

BASE_STEP_MS = 4.5      # T_base（§4.5.2）
VERIFY_GROWTH = 0.06    # growth（§4.5.2）
DRAFT_STEP_MS = 0.07    # c：1B-Q4 每步草稿前向耗时（§4.5.1）
HYSTERESIS = 0.08       # 8% 迟滞（§4.5.5-2）
MIN_ALPHA = 0.35        # 冷却阈值（§4.5.5-3）
COOLDOWN_TRIGGER = 3    # 连续 3 步低于 min_alpha 即冷却（§4.5.5-3）
COOLDOWN_STEPS = 32     # 冷却 32 步（§4.5.5-3）
ALPHA_WINDOW = 0.8      # α 的指数滑动窗口系数
TBASE_WINDOW = 0.8      # T_base 的 EWMA 系数


# ------------------------------------------------------------------ 枚举

class Domain(IntEnum):
    """域。顺序与 §4.5.2 表里 α=0.5/0.7/0.85 的语境一致。"""

    MATH = 0        # 数学：域上限 3（方案「数学 2~3」取上限）
    GENERAL = 1     # 对话：域上限 6
    CODE = 2        # 代码：域上限 8


DOMAIN_NAMES = ["MATH", "GENERAL", "CODE"]
DOMAIN_MATH = int(Domain.MATH)
DOMAIN_GENERAL = int(Domain.GENERAL)
DOMAIN_CODE = int(Domain.CODE)
DOMAIN_CAP = {
    DOMAIN_MATH: 3,
    DOMAIN_GENERAL: 6,
    DOMAIN_CODE: 8,
}


class Tier(IntEnum):
    """草稿档位。FALLBACK=不猜（τ=1）；NGRAM=零成本上下文续写；两档 DRAFT 走小模型。"""

    FALLBACK = 0
    NGRAM = 1
    DRAFT_1B = 2
    DRAFT_4B = 3


TIER_FALLBACK = int(Tier.FALLBACK)
TIER_NGRAM = int(Tier.NGRAM)
TIER_DRAFT_1B = int(Tier.DRAFT_1B)
TIER_DRAFT_4B = int(Tier.DRAFT_4B)
TIER_NAMES = ["FALLBACK", "NGRAM", "DRAFT_1B", "DRAFT_4B"]


# ------------------------------------------------------------------ 纯函数

def p_step_ms(
    k: int,
    t_base: float = BASE_STEP_MS,
    growth: float = VERIFY_GROWTH,
    c: float = DRAFT_STEP_MS,
) -> float:
    """解草稿 k 个 token 时的一步总耗时（毫秒）。见模块头 §一 的闭式。"""
    return t_base * (1.0 + growth * float(k)) + c * float(k)


def tau_of(alpha: float, k: int) -> float:
    """逐位衰减模型的期望接受长度 τ = 1 + α + α² + … + αᵏ。"""
    acc = 1.0
    s = 1.0
    i = 0
    while i < k:
        acc *= alpha
        s += acc
        i += 1
    return s


def tps(alpha: float, k: int, t_base: float = BASE_STEP_MS) -> float:
    """每秒 token 数。k=0 表示不猜（FALLBACK），此时 τ=1、无草稿成本。"""
    if k <= 0:
        return 1000.0 / t_base
    return tau_of(alpha, k) / p_step_ms(k, t_base) * 1000.0


def best_k(alpha: float, cap: int, t_base: float = BASE_STEP_MS) -> int:
    """k* = argmax τ(k)/(T_base(1+gk)+ck)，同分取较小 k。cap<1 视为 0（回退）。"""
    if cap < 1:
        return 0
    best = 1
    best_score = tps(alpha, 1, t_base)
    k = 2
    while k <= cap:
        score = tps(alpha, k, t_base)
        # 严格大于 + 极小量：平局时保留较小 k（§4.5.2「同分取较小 k」）。
        if score > best_score + 1e-12:
            best_score = score
            best = k
        k += 1
    return best


def select_tier(domain: int, alpha: float, cap_hit: bool) -> int:
    """§4.5.4 三级串联的判定顺序。"""
    if cap_hit:
        return TIER_NGRAM
    if alpha < MIN_ALPHA:
        return TIER_FALLBACK
    if domain == DOMAIN_CODE and alpha >= 0.8:
        return TIER_DRAFT_4B
    return TIER_DRAFT_1B


def batch_k(ks: "list[int]") -> int:
    """同一 batch 的 k_max 取最保守值（§4.5.5 末段 / §4.5.6「k_max 由最保守域决定」）。

    空 batch → 0（不猜）。
    """
    if len(ks) == 0:
        return 0
    m = ks[0]
    i = 1
    while i < len(ks):
        if ks[i] < m:
            m = ks[i]
        i += 1
    return m


def bucket_position(position: int, bucket: int = 4, max_buckets: int = 4) -> int:
    """把序列内绝对位置折成 §4.5.5-1「逐位」α 统计用的位置桶。

    方案要求 α 按「逐位」估计（不能池化），但真正给每个绝对位置存一份统计不现实。
    这里用「每 ``bucket`` 个连续位置一桶，最多 ``max_buckets`` 桶，超出全并入末桶」的
    朴素分桶：默认 bucket=4, max_buckets=4 → 位置 0-3→0，4-7→1，8-11→2，>=12→3。
    """
    if bucket < 1:
        raise ValueError("bucket must be >= 1")
    if max_buckets < 1:
        raise ValueError("max_buckets must be >= 1")
    idx = position // bucket
    last = max_buckets - 1
    return idx if idx < last else last


# ------------------------------------------------------------------ 门控策略

class DraftPolicy:
    """α 在线估计 + k 自适应 + 冷却状态机。逐条对应 §4.5.5 三项。

    状态 key 是 ``(tier, domain, position)``：同一个域/档位/位置桶各记一份 α，
    这与 §4.5.5-1「不要池化 accepted/drafted」一致——池化会让 α 系统性偏低、k 选小。
    """

    def __init__(self, t_base: float = BASE_STEP_MS):
        self.t_base = t_base
        self.tick = 0
        self._acc: dict = {}             # (tier,domain,position) -> EWMA(accepted)
        self._trials: dict = {}          # (tier,domain,position) -> EWMA(drafted)
        self._low_streak: dict = {}      # key -> 连续低 α 步数
        self._cooldown_until: dict = {}  # key -> 冷却结束 tick
        self._last_k: dict = {}          # key -> 上一选择的 k（迟滞基准）

    # -- α ----------------------------------------------------------

    def record(
        self,
        tier: int,
        domain: int,
        position: int,
        accepted: int,
        drafted: int,
        step_ms: float,
    ) -> None:
        """记录一步草稿结果；同时更新 α 累加器、T_base、冷却状态。

        ``step_ms`` 单位为**毫秒**（与 ``T_base`` 同单位）。调用方若拿到的是秒，须先 ×1000。
        """
        key = (tier, domain, position)
        a = self._acc.get(key)
        if a is None:
            self._acc[key] = ALPHA_WINDOW * 0.0 + float(accepted)
            self._trials[key] = ALPHA_WINDOW * 0.0 + float(drafted)
        else:
            self._acc[key] = ALPHA_WINDOW * a + float(accepted)
            self._trials[key] = ALPHA_WINDOW * self._trials[key] + float(drafted)

        # T_base 用实测单步耗时反解并 EWMA 更新（§4.5.5-2）。
        self.t_base = TBASE_WINDOW * self.t_base + (1.0 - TBASE_WINDOW) * float(step_ms)

        # 冷却状态机（§4.5.5-3）：逐位接受率连续 COOLDOWN_TRIGGER 步 < MIN_ALPHA 即冷却。
        est = self.alpha_of(tier, domain, position)
        if est < MIN_ALPHA:
            streak = self._low_streak.get(key, 0) + 1
            self._low_streak[key] = streak
            if streak >= COOLDOWN_TRIGGER:
                self._cooldown_until[key] = self.tick + COOLDOWN_STEPS
                self._low_streak[key] = 0
        else:
            self._low_streak[key] = 0

    def alpha_of(self, tier: int, domain: int, position: int) -> float:
        """Laplace 平滑后的 α；空状态 = 1/2。（§4.5.5-1 明确禁止池化 accepted/drafted）"""
        key = (tier, domain, position)
        acc = self._acc.get(key, 0.0)
        tri = self._trials.get(key, 0.0)
        return (acc + 1.0) / (tri + 2.0)

    def in_cooldown(self, tier: int, domain: int, position: int) -> bool:
        key = (tier, domain, position)
        until = self._cooldown_until.get(key)
        if until is None:
            return False
        return self.tick < until

    # -- k ----------------------------------------------------------

    def k_for(self, tier: int, domain: int, position: int) -> int:
        """选定本步 k：冷却→0，NGRAM/FALLBACK→0，否则 argmax + 8% 迟滞。"""
        if tier == TIER_NGRAM or tier == TIER_FALLBACK:
            return 0
        if self.in_cooldown(tier, domain, position):
            return 0
        key = (tier, domain, position)
        alpha = self.alpha_of(tier, domain, position)
        cap = DOMAIN_CAP.get(domain, 0)
        new_k = best_k(alpha, cap, self.t_base)
        cur = self._last_k.get(key)
        if cur is None:
            self._last_k[key] = new_k
            return new_k
        # 8% 迟滞：只有新 k 的 TPS 超出当前 k 的 8% 才切换，避免 tier/k 抖动。
        if new_k != cur:
            if tps(alpha, new_k, self.t_base) > tps(alpha, cur, self.t_base) * (
                1.0 + HYSTERESIS
            ):
                self._last_k[key] = new_k
                return new_k
        return cur

    # -- 时间轴 ------------------------------------------------------

    def advance(self, n: int = 1) -> None:
        """推进逻辑时钟（decode 步）。冷却窗口按 tick 计。"""
        self.tick += n


# ------------------------------------------------------------------ n-gram 草稿

class NgramIndex:
    """上下文 n-gram 索引（§4.5.4 第一档「n-gram lookup，成本≈0」）。

    只做确定性的「最长后缀命中 + 频次最高（同频取小 id）」续写，不做概率建模——
    这一档的价值全在零显存零带宽，不在猜得准。
    """

    def __init__(self, order: int = 3):
        self.order = order
        self._counts: dict = {}    # tuple(int) -> dict[int, int]

    def add(self, tokens: "list[int]") -> None:
        """把一段 token 序列的全部 1..order 阶后缀喂进计数表。"""
        n = len(tokens)
        pos = 0
        while pos < n:
            hi = 1
            while hi <= self.order:
                lo = pos - hi + 1
                if lo < 0:
                    break
                key = tuple(tokens[lo:pos + 1])
                nxt = tokens[pos + 1] if pos + 1 < n else None
                if nxt is not None:
                    bucket = self._counts.get(key)
                    if bucket is None:
                        bucket = {}
                        self._counts[key] = bucket
                    bucket[nxt] = bucket.get(nxt, 0) + 1
                hi += 1
            pos += 1

    def propose(self, history: "list[int]", k: int) -> "list[int]":
        """按「最长后缀 → 高频 → 小 id」贪心续写至多 k 个 token，命中不到就停。"""
        out: "list[int]" = []
        seq = list(history)
        step = 0
        while step < k:
            pick = None
            hi = self.order
            while hi >= 1:
                if len(seq) >= hi:
                    key = tuple(seq[len(seq) - hi:])
                    bucket = self._counts.get(key)
                    if bucket is not None and len(bucket) > 0:
                        best_tok = None
                        best_cnt = -1
                        for tok in bucket.keys():
                            cnt = bucket[tok]
                            if cnt > best_cnt or (
                                cnt == best_cnt
                                and (best_tok is None or tok < best_tok)
                            ):
                                best_cnt = cnt
                                best_tok = tok
                        pick = best_tok
                        break
                hi -= 1
            if pick is None:
                break
            out.append(pick)
            seq.append(pick)
            step += 1
        return out


__all__ = [
    "BASE_STEP_MS",
    "VERIFY_GROWTH",
    "DRAFT_STEP_MS",
    "HYSTERESIS",
    "MIN_ALPHA",
    "COOLDOWN_TRIGGER",
    "COOLDOWN_STEPS",
    "ALPHA_WINDOW",
    "TBASE_WINDOW",
    "Domain",
    "Tier",
    "DOMAIN_NAMES",
    "DOMAIN_MATH",
    "DOMAIN_GENERAL",
    "DOMAIN_CODE",
    "DOMAIN_CAP",
    "TIER_FALLBACK",
    "TIER_NGRAM",
    "TIER_DRAFT_1B",
    "TIER_DRAFT_4B",
    "TIER_NAMES",
    "p_step_ms",
    "tau_of",
    "tps",
    "best_k",
    "select_tier",
    "batch_k",
    "bucket_position",
    "DraftPolicy",
    "NgramIndex",
]
