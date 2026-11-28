"""``deepinfer.engine.spec_decode`` 的纯逻辑测试。

为什么要手工注入 ``sys.modules``：``spec_decode`` 里有
``from deepinfer.engine.draft_policy import ...``，正常导入会先执行
``deepinfer/engine/__init__.py``，而它会导入 kv_cache → torch。本测试只关心
控制面（纯 Python），所以先放一个空的 ``deepinfer.engine`` 占位，再按文件路径
逐个加载被测模块——这样无需 torch 也能跑。
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _install_engine_namespace() -> None:
    if "deepinfer.engine" in sys.modules:
        return
    import deepinfer  # noqa: F401  （deepinfer/__init__.py 不 import torch）

    pkg = types.ModuleType("deepinfer.engine")
    pkg.__path__ = [str(_REPO / "deepinfer" / "engine")]
    sys.modules["deepinfer.engine"] = pkg


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_install_engine_namespace()
dp = _load("deepinfer.engine.draft_policy", _REPO / "deepinfer/engine/draft_policy.py")
sd = _load("deepinfer.engine.spec_decode", _REPO / "deepinfer/engine/spec_decode.py")


# ------------------------------------------------------------------ match_prefix


def test_match_prefix_all_accepted() -> None:
    assert sd.match_prefix([1, 2, 3], [1, 2, 3, 9]) == 3


def test_match_prefix_first_mismatch() -> None:
    assert sd.match_prefix([7, 2, 3], [1, 2, 3, 9]) == 0


def test_match_prefix_partial() -> None:
    assert sd.match_prefix([1, 2, 9], [1, 2, 3, 9]) == 2


def test_match_prefix_empty_draft() -> None:
    assert sd.match_prefix([], [5]) == 0


def test_match_prefix_picks_shorter() -> None:
    # draft 比 picks 长时只比对到 picks 长度，不越界。
    assert sd.match_prefix([1, 2, 3], [1, 2]) == 2


# ------------------------------------------------------------------ plan_k


def _policy_with_alpha(alpha: float, domain: int = dp.DOMAIN_GENERAL) -> object:
    """构造一个 α 已被压到给定值的策略（靠喂接受率逼近，而非改私有字段）。"""
    p = dp.DraftPolicy()
    # 用一次大权重的 record 把 EWMA 拉到目标值附近：α≈(acc+1)/(tri+2)
    tri = 1000.0
    acc = alpha * (tri + 2.0) - 1.0
    p._acc[(dp.TIER_DRAFT_1B, domain, 0)] = acc
    p._trials[(dp.TIER_DRAFT_1B, domain, 0)] = tri
    return p


def test_plan_k_zero_when_sampling() -> None:
    p = _policy_with_alpha(0.85)
    k = sd.plan_k(
        p, tier=dp.TIER_DRAFT_1B, domain=dp.DOMAIN_GENERAL,
        position=0, temperature=0.7, remaining=64,
    )
    assert k == 0


def test_plan_k_zero_when_remaining_tiny() -> None:
    p = _policy_with_alpha(0.85)
    for remaining in (0, 1):
        assert sd.plan_k(
            p, tier=dp.TIER_DRAFT_1B, domain=dp.DOMAIN_GENERAL,
            position=0, temperature=0.0, remaining=remaining,
        ) == 0


def test_plan_k_clamped_by_remaining() -> None:
    p = _policy_with_alpha(0.95)
    # 剩余 3 → k 最多 2（留 1 个给必然产出的 token）。
    k = sd.plan_k(
        p, tier=dp.TIER_DRAFT_1B, domain=dp.DOMAIN_GENERAL,
        position=0, temperature=0.0, remaining=3,
    )
    assert k <= 2


def test_plan_k_ngram_uses_domain_cap() -> None:
    """NGRAM 档零成本 → 取满域上限（policy.k_for 对它恒 0，由 plan_k 补）。"""
    p = _policy_with_alpha(0.95)
    assert p.k_for(dp.TIER_NGRAM, dp.DOMAIN_GENERAL, 0) == 0
    assert sd.plan_k(
        p, tier=dp.TIER_NGRAM, domain=dp.DOMAIN_GENERAL,
        position=0, temperature=0.0, remaining=64,
    ) == dp.DOMAIN_CAP[dp.DOMAIN_GENERAL]
    assert sd.plan_k(
        p, tier=dp.TIER_NGRAM, domain=dp.DOMAIN_MATH,
        position=0, temperature=0.0, remaining=64,
    ) == dp.DOMAIN_CAP[dp.DOMAIN_MATH]
    # remaining 仍然硬裁剪
    assert sd.plan_k(
        p, tier=dp.TIER_NGRAM, domain=dp.DOMAIN_CODE,
        position=0, temperature=0.0, remaining=3,
    ) == 2


def test_plan_k_fallback_tier_is_zero() -> None:
    p = _policy_with_alpha(0.95)
    assert sd.plan_k(
        p, tier=dp.TIER_FALLBACK, domain=dp.DOMAIN_GENERAL,
        position=0, temperature=0.0, remaining=64,
    ) == 0


def test_plan_k_matches_policy_k_for() -> None:
    """无约束时 plan_k 必须与 policy.k_for 一致（不做额外改写）。"""
    p = _policy_with_alpha(0.9, domain=dp.DOMAIN_CODE)
    want = p.k_for(dp.TIER_DRAFT_1B, dp.DOMAIN_CODE, 0)
    got = sd.plan_k(
        p, tier=dp.TIER_DRAFT_1B, domain=dp.DOMAIN_CODE,
        position=0, temperature=0.0, remaining=256,
    )
    assert got == want


# ------------------------------------------------------------------ resolve_tier


def test_resolve_tier_downgrades_without_model() -> None:
    # CODE 域 + α≥0.8 → select_tier 给 DRAFT_4B；没有草稿模型时必须降 NGRAM。
    assert dp.select_tier(dp.DOMAIN_CODE, 0.9, False) == dp.TIER_DRAFT_4B
    assert sd.resolve_tier(dp.DOMAIN_CODE, 0.9, has_draft_model=False) == dp.TIER_NGRAM


def test_resolve_tier_keeps_with_model() -> None:
    assert sd.resolve_tier(dp.DOMAIN_CODE, 0.9, has_draft_model=True) == dp.TIER_DRAFT_4B


def test_resolve_tier_fallback_preserved() -> None:
    # α 低于 MIN_ALPHA → FALLBACK，不该被降级规则改写。
    assert sd.resolve_tier(dp.DOMAIN_GENERAL, 0.1, has_draft_model=False) == dp.TIER_FALLBACK


# ------------------------------------------------------------------ plan_batch_km1


def test_plan_batch_km1_takes_min() -> None:
    assert sd.plan_batch_km1([6, 3, 8]) == 3
    assert sd.plan_batch_km1([8]) == 8


def test_plan_batch_km1_zero_poisons_batch() -> None:
    """混进一个 temperature>0 的请求（k=0）就把整批压到 0——§4.5.6 的硬规矩。"""
    assert sd.plan_batch_km1([6, 0, 8]) == 0
    assert sd.plan_batch_km1([]) == 0


# ------------------------------------------------------------------ 提案器


def test_scripted_proposer_slices_by_history_length() -> None:
    # history 就是 generated_ids：长度 = 已生成数 = 下一个 token 的脚本下标。
    prop = sd.ScriptedProposer([10, 11, 12, 13, 14])
    assert prop.propose([99, 99], 2) == [12, 13]
    assert prop.propose([99, 99, 99], 3) == [13, 14]
    assert prop.propose([99] * 4, 5) == [14]          # 脚本用到头就短返回
    assert prop.propose([], 2) == [10, 11]            # 还没生成过 → 从头取


def test_scripted_proposer_zero_k() -> None:
    assert sd.ScriptedProposer([1, 2, 3]).propose([0], 0) == []


def test_ngram_proposer_observes_and_proposes() -> None:
    prop = sd.NgramProposer(order=2)
    prop.observe([1, 2, 5])
    prop.observe([4, 2, 3])
    # 最长后缀 (1,2)→5 优先于 unigram (2)→小 id 3
    assert prop.propose([1, 2], 1) == [5]


def test_ngram_proposer_empty_index() -> None:
    assert sd.NgramProposer(order=3).propose([1, 2], 4) == []


def test_null_proposer() -> None:
    assert sd.NullProposer().propose([1, 2], 5) == []


def test_proposer_set_uses_default_factory_per_request() -> None:
    made: list[object] = []

    def factory(req):
        made.append(req)
        return sd.NullProposer()

    s = sd.ProposerSet(factory)
    a, b = object(), object()
    pa, pb = s.for_request(a), s.for_request(b)
    assert pa is not pb              # 每请求一份，不共享
    assert made == [a, b]


def test_proposer_set_per_request_hook_wins() -> None:
    mine = sd.ScriptedProposer([7, 8])
    s = sd.ProposerSet(lambda r: sd.NullProposer(), per_request=lambda r: mine if r == "a" else None)
    assert s.for_request("a") is mine
    assert isinstance(s.for_request("b"), sd.NullProposer)


# ------------------------------------------------------------------ accepted_and_bonus


def test_accepted_and_bonus_all_accepted() -> None:
    draft = [1, 2, 3]
    picks = [1, 2, 3, 42]              # 全接受 → bonus 是 picks[3]
    tokens, m = sd.accepted_and_bonus(draft, picks, budget=64)
    assert m == 3
    assert tokens == [1, 2, 3, 42]
    assert len(tokens) == m + 1


def test_accepted_and_bonus_reject_first() -> None:
    tokens, m = sd.accepted_and_bonus([1, 2, 3], [9, 2, 3, 42], budget=64)
    assert m == 0
    assert tokens == [9]


def test_accepted_and_bonus_reject_middle() -> None:
    tokens, m = sd.accepted_and_bonus([1, 2, 3], [1, 2, 9, 42], budget=64)
    assert m == 2
    assert tokens == [1, 2, 9]


def test_accepted_and_bonus_budget_clamp() -> None:
    # 只剩 2 个名额：最多接受 1 个草稿 + 1 个位上的 token。
    tokens, m = sd.accepted_and_bonus([1, 2, 3], [1, 2, 3, 42], budget=2)
    assert m == 1
    assert tokens == [1, 2]
    assert len(tokens) <= 2


def test_accepted_and_bonus_budget_one() -> None:
    tokens, m = sd.accepted_and_bonus([1, 2, 3], [1, 2, 3, 42], budget=1)
    assert m == 0
    assert tokens == [1]


def test_accepted_and_bonus_budget_exhausted() -> None:
    tokens, m = sd.accepted_and_bonus([1, 2], [1, 2, 3], budget=0)
    assert tokens == []
    assert m == 0


def test_accepted_and_bonus_invariant_tokens_len() -> None:
    """核心不变量：tokens 长度恒等于 m+1，且不超 budget。"""
    draft = [5, 6, 7, 8]
    for picks in ([5, 6, 7, 8, 1], [5, 9, 7, 8, 1], [9, 6, 7, 8, 1], [5, 6, 7, 9, 1]):
        for budget in range(1, 8):
            tokens, m = sd.accepted_and_bonus(draft, picks, budget=budget)
            assert len(tokens) == m + 1
            assert len(tokens) <= budget


# ------------------------------------------------------------------ 端到端一致性


def test_speculation_equals_token_by_token_under_perfect_draft() -> None:
    """形态 A 的核心判据（纯逻辑层预演）。

    若草稿永远猜对，那么「一次接受 m+1 个」与「逐 token 跑 m+1 次」产出的
    序列必须完全相同——这正是调度器侧要用真模型验证的等价性。
    """
    truth = [11, 12, 13, 14, 15, 16]
    budget = len(truth)
    prop = sd.ScriptedProposer(truth)

    spec_out: list[int] = []
    while len(spec_out) < budget:
        hist = list(spec_out)
        k = min(3, budget - len(hist) - 1)
        draft = prop.propose(hist, k)
        picks = truth[len(hist) : len(hist) + len(draft) + 1]
        tokens, _ = sd.accepted_and_bonus(draft, picks, budget=budget - len(hist))
        if not tokens:
            break
        spec_out.extend(tokens)

    assert spec_out == truth
