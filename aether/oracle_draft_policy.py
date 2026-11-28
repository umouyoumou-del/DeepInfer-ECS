"""specdecode/draft_policy 的参考实现（oracle）——《300tps-融合方案》§4.5 的**可执行规格**。

与前面几轮（engine_type / span_index）不同，本模块在仓库里**没有 Python 原版**：
方案 §9 明确划界「α 在线估计、k 自适应、域分类、n-gram 索引、冷却状态机 —— 全是控制面，
正是 Aether 擅长的」。所以这里的 oracle 不是"转写原版"，而是**把方案文字钉成可执行规格**，
Aether 侧必须与它逐位一致。

════════════════════════════════════════════════════════════════════════
一、公式的来源与自证（这一段是本文件最重要的部分）
════════════════════════════════════════════════════════════════════════

§4.5.2 给了一张「不同 α × k 下的 TPS」表，但**没有写出 T_step 的公式**，只写了
「逐位衰减模型 τ = 1 + Σαⁱ，比 1+αk 更贴近现实」，参数 `T_base=4.5 ms`、`growth=0.06`。

我反解出 T_step 的闭式，并对整张表做了逐格验算：

    T_step(k) = T_base · (1 + growth·k) + c · k          （毫秒）
              = 4.5 · (1 + 0.06·k) + 0.07 · k

其中 c = 0.07 ms 恰好是 §4.5.1 表里「1B Q4 / 0.5 GB / **0.07 ms**」那一行的草稿单步耗时。
即：growth·T_base 项是「验证变长前缀带来的主模型单步增长」，c·k 项是「草稿模型自己跑 k 次前向」。
两个常数在文档内部自洽，不是凑出来的。

验算结果（下方 `_doc_table_selfcheck()` 会硬断言，不符即抛错）：

    α=0.50 → [310, 338, 340, 331, 318, 303]   与 §4.5.2 原表逐格相同
    α=0.70 → [351, 423, 459, 473, 474, 468]   同上
    α=0.85 → [382, 497, 577, 633, 670, 693]   同上

这条自证的意义：如果我把公式理解错了，本 oracle 连基准都生不出来，而不是"生出一份错的基准"。

════════════════════════════════════════════════════════════════════════
二、§4.5.5「门控三件事」的具体化（方案只给规则、未给数值的地方，在此钉死）
════════════════════════════════════════════════════════════════════════

1. **α 在线估计**（原文）：「按 (档位, 域, 位置) 维护 accepts/trials 计数，指数滑动窗口
   + Laplace 平滑。**不要用池化的 accepted/drafted**」。
   → 本实现：每个 key=(tier, domain, position) 各存一对 EWMA 累加器，
     `acc ← w·acc + accepted`、`trials ← w·trials + drafted`，`α = (acc+1)/(trials+2)`。
     空状态时 α = 1/2 = 0.5，无需特判（Laplace 先验自然给出）。

2. **k 自适应**（原文）：`k* = argmax τ(k)/(T_base·(1+g·k) + k·c)`，`T_base` 用实测单步耗时
   反解并 EWMA 更新；**切换档位加 8% 迟滞**。
   → 本实现：`best_k()` 在 [1, cap] 上取 TPS 最大者（同分取小 k）；
     迟滞：仅当 `tps(k_new) > tps(k_cur)·1.08` 才切换，否则维持上一 k。
     `T_base ← 0.8·T_base + 0.2·step_ms`（EWMA，窗口 0.8）。

3. **退避与冷却**（原文）：逐位接受率**连续 3 步**低于 `min_alpha=0.35` → 关闭草稿并
   **冷却 32 步**；冷却期间只看不猜。域上限：数学 2~3、对话 6、代码 8。
   → 本实现：`DOMAIN_CAP = {MATH:3, GENERAL:6, CODE:8}`（数学取上限 3），
     `low_streak[key]` 连续计数、命中 3 立即置 `cooldown_until[key] = tick + 32` 并清零 streak。

════════════════════════════════════════════════════════════════════════
三、方案未给、由本规格补齐的少量约定（Aether 侧照抄，不许"改良"）
════════════════════════════════════════════════════════════════════════

* `Domain` 三值：MATH=0 / GENERAL=1 / CODE=2（顺序即 §4.5.2 表里 α=0.5/0.7/0.85 的语境顺序）。
* `Tier` 四值：FALLBACK=0（τ=1，不猜）/ NGRAM=1（零成本）/ DRAFT_1B=2 / DRAFT_4B=3。
* `select_tier(domain, alpha, cap_hit)`：文档 §4.5.4「三级串联」的判定顺序——
  ngram 命中 → NGRAM；否则 α<min_alpha → FALLBACK；否则 CODE 且 α≥0.8 → DRAFT_4B；否则 DRAFT_1B。
* `batch_k(ks)`：§4.5.5「k_max 必须由 batch 内最保守的域决定」→ 直接取 min（空 batch 返回 0）。
* `NgramIndex`：orders 1..N 的计数表；`propose()` 每步取「最长后缀命中 + 频次最高（同频取小 id）」。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# ------------------------------------------------------------------ 常量

BASE_STEP_MS = 4.5      # T_base（§4.5.2）
VERIFY_GROWTH = 0.06    # growth（§4.5.2）
DRAFT_STEP_MS = 0.07    # c：1B-Q4 每步草稿前向耗时（§4.5.1）
HYSTERESIS = 0.08       # 8% 迟滞（§4.5.5-2）
MIN_ALPHA = 0.35        # 冷却阈值（§4.5.5-3）
COOLDOWN_TRIGGER = 3    # 连续 3 步（§4.5.5-3）
COOLDOWN_STEPS = 32     # 冷却 32 步（§4.5.5-3）
ALPHA_WINDOW = 0.8      # α 的指数滑动窗口系数
TBASE_WINDOW = 0.8      # T_base 的 EWMA 系数

# 域枚举与上限。顺序 = (MATH, GENERAL, CODE)。
DOMAIN_NAMES = ["MATH", "GENERAL", "CODE"]
DOMAIN_MATH = 0
DOMAIN_GENERAL = 1
DOMAIN_CODE = 2
DOMAIN_CAP = {DOMAIN_MATH: 3, DOMAIN_GENERAL: 6, DOMAIN_CODE: 8}

# 档位枚举。
TIER_FALLBACK = 0
TIER_NGRAM = 1
TIER_DRAFT_1B = 2
TIER_DRAFT_4B = 3
TIER_NAMES = ["FALLBACK", "NGRAM", "DRAFT_1B", "DRAFT_4B"]


# ------------------------------------------------------------------ 纯函数

def p_step_ms(k: int, t_base: float = BASE_STEP_MS,
              growth: float = VERIFY_GROWTH, c: float = DRAFT_STEP_MS) -> float:
    """解草稿 k 个 token 时的一步总耗时（毫秒）。见文件头 §一 的闭式推导。"""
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
    """同一 batch 的 k_max 取最保守值（§4.5.5 末段）。空 batch → 0。"""
    if len(ks) == 0:
        return 0
    m = ks[0]
    i = 1
    while i < len(ks):
        if ks[i] < m:
            m = ks[i]
        i += 1
    return m


# ------------------------------------------------------------------ 门控策略

class DraftPolicy:
    """α 在线估计 + k 自适应 + 冷却状态机。逐条对应 §4.5.5 三项。"""

    def __init__(self, t_base: float = BASE_STEP_MS):
        self.t_base = t_base
        self.tick = 0
        self._acc: dict = {}       # (tier,domain,position) -> EWMA(accepted)
        self._trials: dict = {}    # (tier,domain,position) -> EWMA(drafted)
        self._low_streak: dict = {}      # key -> 连续低 α 步数
        self._cooldown_until: dict = {}  # key -> 冷却结束 tick
        self._last_k: dict = {}          # key -> 上一选择的 k（迟滞基准）

    # -- α ----------------------------------------------------------
    def record(self, tier: int, domain: int, position: int,
               accepted: int, drafted: int, step_ms: float) -> None:
        """记录一步草稿结果；同时更新 α 累加器、T_base、冷却状态。"""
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

        # 冷却状态机（§4.5.5-3）。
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
        # 8% 迟滞：只有新 k 的 TPS 超出当前 k 的 8% 才切换。
        if new_k != cur:
            if tps(alpha, new_k, self.t_base) > tps(alpha, cur, self.t_base) * (1.0 + HYSTERESIS):
                self._last_k[key] = new_k
                return new_k
        return cur

    # -- 时间轴 ------------------------------------------------------
    def advance(self, n: int = 1) -> None:
        self.tick += n


# ------------------------------------------------------------------ n-gram 草稿

class NgramIndex:
    """上下文 n-gram 索引（§4.5.4 第一档「n-gram lookup，成本≈0」）。

    只做确定性的「最长后缀命中 + 频次最高」续写，不做概率建模——
    这一档的价值全在零显存零带宽，不在猜得准。
    """

    def __init__(self, order: int = 3):
        self.order = order
        self._counts: dict = {}    # tuple(int) -> dict[int,int]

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
                            if cnt > best_cnt or (cnt == best_cnt and (best_tok is None or tok < best_tok)):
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


# ------------------------------------------------------------------ §4.5.2 表自证

_DOC_TABLE = {
    0.50: [310, 338, 340, 331, 318, 303],
    0.70: [351, 423, 459, 473, 474, 468],
    0.85: [382, 497, 577, 633, 670, 693],
}


def _doc_table_selfcheck() -> None:
    """用 p_step_ms + tau_of 重建 §4.5.2 整张表；任何一格与原文不符即抛错。

    这是本 oracle 的「地基」：它证明我对公式的理解与方案作者一致，
    而不是我自造了一套看起来合理的数。
    """
    for alpha, want in _DOC_TABLE.items():
        got = [int(round(tps(alpha, k) )) for k in range(1, 7)]
        if got != want:
            raise AssertionError(
                f"§4.5.2 表无法复现：alpha={alpha} got={got} want={want}")


# ------------------------------------------------------------------ 基准导出

def _f(x: float) -> str:
    """浮点一律 str() 编码，与 Aether 侧 str(float) 逐字一致（P4 已实测 8 个样本）。"""
    return str(x)


def build_expected() -> dict:
    _doc_table_selfcheck()

    out: dict = {}

    # 1) 常量快照
    out["constants"] = {
        "base_step_ms": _f(BASE_STEP_MS),
        "verify_growth": _f(VERIFY_GROWTH),
        "draft_step_ms": _f(DRAFT_STEP_MS),
        "hysteresis": _f(HYSTERESIS),
        "min_alpha": _f(MIN_ALPHA),
        "cooldown_trigger": COOLDOWN_TRIGGER,
        "cooldown_steps": COOLDOWN_STEPS,
        "alpha_window": _f(ALPHA_WINDOW),
        "tbase_window": _f(TBASE_WINDOW),
    }
    out["domain_names"] = DOMAIN_NAMES
    out["domain_cap"] = {DOMAIN_NAMES[d]: DOMAIN_CAP[d] for d in DOMAIN_CAP}
    out["tier_names"] = TIER_NAMES

    # 2) p_step / tau / tps 表（k=0..6）。k=0 是 FALLBACK（τ=1，无草稿成本）。
    pstep = {}
    for k in range(0, 7):
        pstep[str(k)] = _f(p_step_ms(k))
    out["p_step_ms"] = pstep

    tau_tps = {}
    for alpha in [0.50, 0.70, 0.85]:
        rows = {}
        for k in range(0, 7):
            rows[str(k)] = {"tau": _f(tau_of(alpha, k)), "tps": _f(tps(alpha, k))}
        tau_tps[_f(alpha)] = rows
    out["tau_tps"] = tau_tps

    # 3) §4.5.2 表复现值（整数 TPS）——与文档原表对照的落地版
    doc_rows = {}
    for alpha in [0.50, 0.70, 0.85]:
        doc_rows[_f(alpha)] = [int(round(tps(alpha, k))) for k in range(1, 7)]
    out["doc_table"] = doc_rows

    # 4) k* 一览（无迟滞），cap 取各自域上限
    kstar = {}
    for alpha in [0.50, 0.60, 0.70, 0.80, 0.85]:
        kstar[_f(alpha)] = {
            "math": best_k(alpha, DOMAIN_CAP[DOMAIN_MATH]),
            "general": best_k(alpha, DOMAIN_CAP[DOMAIN_GENERAL]),
            "code": best_k(alpha, DOMAIN_CAP[DOMAIN_CODE]),
        }
    out["kstar"] = kstar

    # 5) select_tier 真值表
    tier_cases = []
    for domain in [DOMAIN_MATH, DOMAIN_GENERAL, DOMAIN_CODE]:
        for alpha in [0.20, 0.50, 0.85]:
            for hit in [False, True]:
                tier_cases.append({
                    "domain": DOMAIN_NAMES[domain],
                    "alpha": _f(alpha),
                    "cap_hit": hit,
                    "tier": TIER_NAMES[select_tier(domain, alpha, hit)],
                })
    out["tier_cases"] = tier_cases

    # 6) batch_k
    out["batch_k"] = {
        "empty": batch_k([]),
        "single": batch_k([5]),
        "mixed": batch_k([6, 3, 8]),
        "all_zero": batch_k([0, 0]),
    }

    # 7) α 估计与冷却：逐步重放，导出每步的 alpha / k / cooldown 快照
    out["policy_trace"] = _policy_trace()

    # 8) n-gram 续写
    out["ngram"] = _ngram_cases()

    return out


def _policy_trace() -> dict:
    """一段确定性轨迹：先高接受率，再突然塌陷，验证「冷却 32 步」真的触发。"""
    pol = DraftPolicy()
    tier = TIER_DRAFT_1B
    domain = DOMAIN_GENERAL
    position = 0

    def snap(pol: DraftPolicy) -> dict:
        return {
            "alpha": _f(pol.alpha_of(tier, domain, position)),
            "k": pol.k_for(tier, domain, position),
            "cd": pol.in_cooldown(tier, domain, position),
            "tick": pol.tick,
        }

    trace = []
    # 阶段 A：每步接受 3/4，跑 5 步（α 稳定上升，不触发冷却；k 应停在 5）
    for _ in range(5):
        pol.record(tier, domain, position, accepted=3, drafted=4, step_ms=5.58)
        trace.append(snap(pol))
        pol.advance(1)

    # 阶段 B：接受率塌到 0/4，连跑 5 步。连续 3 步 α<0.35 →
    #   在 tick=7/8/9 累积 streak=1/2/3，tick=9 处理完后 cooldown_until=9+32=41。
    for _ in range(5):
        pol.record(tier, domain, position, accepted=0, drafted=4, step_ms=5.58)
        trace.append(snap(pol))
        pol.advance(1)

    # 冷却中：推进到 tick=40（< 41，应仍在冷却，k 取 0）
    pol.advance(40 - pol.tick)
    trace.append(snap(pol))
    # 冷却结束：tick=41（不在 < 41，冷却解除，k 恢复为非 0）
    pol.advance(1)
    trace.append(snap(pol))

    return {
        "t_base": _f(pol.t_base),
        "steps": trace,
    }


def _ngram_cases() -> dict:
    cases = {}

    # 简单重复里学到的二元转移
    idx = NgramIndex(order=3)
    idx.add([1, 2, 3, 4, 1, 2, 3, 5])
    cases["basic_history_2_3"] = idx.propose([1, 2, 3], 3)
    cases["basic_history_4"] = idx.propose([4], 2)
    cases["basic_nohit"] = idx.propose([9, 9], 2)

    # 高频分支：同 key 下 3 出现过两次，5 一次 → 应选 3（频次优先）
    idx2 = NgramIndex(order=2)
    idx2.add([10, 11, 12])
    idx2.add([10, 11, 12])
    idx2.add([10, 11, 13])
    cases["freq_10_11"] = idx2.propose([10, 11], 1)

    # 同频取小 id：key=(20,) 下 30 和 25 各一次 → 选 25
    idx3 = NgramIndex(order=2)
    idx3.add([20, 30])
    idx3.add([20, 25])
    cases["tie_small_id"] = idx3.propose([20], 1)

    # 最长后缀优先：history=[1,2] 同时命中 bigram(1,2)->5 与 unigram(2)->{5:1,3:1}。
    # 必须取最长的 bigram 得 5；若退化为只看末位 unigram，同频取小 id 会得 3。
    # 这条专门锁死 propose() 的「最长后缀优先」语义（其余用例无法区分）。
    idx5 = NgramIndex(order=2)
    idx5.add([1, 2, 5])
    idx5.add([4, 2, 3])
    cases["longest_suffix"] = idx5.propose([1, 2], 1)

    # k 截断：链 1->2->3->4 只允许出 2 个
    idx4 = NgramIndex(order=1)
    idx4.add([1, 2])
    idx4.add([2, 3])
    idx4.add([3, 4])
    cases["chain_k2"] = idx4.propose([1], 2)

    return cases


def main() -> None:
    expected = build_expected()
    out_path = Path(__file__).resolve().parent / "specdecode_expected_draft_policy.json"
    # 目录名就用 specdecode，与 .ae 模块同级约定一致；Aether 侧从 specdecode/ 读。
    alt = Path(__file__).resolve().parent / "specdecode" / "expected_draft_policy.json"
    alt.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(expected, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    alt.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {alt}  ({len(text)} bytes, {len(expected)} top-level keys)")


if __name__ == "__main__":
    main()
