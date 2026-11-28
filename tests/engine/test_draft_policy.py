"""防漂移对拍：``deepinfer.engine.draft_policy``（生产）⇄ ``aether/oracle_draft_policy.py``（规格）。

生产模块是「规格的搬运」。规格（oracle）负责生成 Aether 侧 169 条断言的基准；生产模块
负责被调度器 import。两者是两份代码，必须**逐函数等价**。本测试就是那把锁：
任何一边改了而另一边没跟上，这里立即红。

刻意不让生产模块 import oracle（那样规格就失去独立性），而是测试期把 oracle 当外部
基准加载进来对比。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from deepinfer.engine import draft_policy as prod


# ------------------------------------------------------------------ 加载规格

def _repo_root() -> Path:
    # tests/engine/test_draft_policy.py -> repo root
    return Path(__file__).resolve().parents[2]


def _load_oracle():
    path = _repo_root() / "aether" / "oracle_draft_policy.py"
    if not path.exists():
        pytest.skip(f"oracle not found at {path}")
    spec = importlib.util.spec_from_file_location("_oracle_draft_policy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


oracle = _load_oracle()


# ------------------------------------------------------------------ 常量

def test_constants_match() -> None:
    for name in (
        "BASE_STEP_MS",
        "VERIFY_GROWTH",
        "DRAFT_STEP_MS",
        "HYSTERESIS",
        "MIN_ALPHA",
        "COOLDOWN_TRIGGER",
        "COOLDOWN_STEPS",
        "ALPHA_WINDOW",
        "TBASE_WINDOW",
    ):
        assert getattr(prod, name) == getattr(oracle, name), name
    assert prod.DOMAIN_CAP == oracle.DOMAIN_CAP
    assert prod.DOMAIN_MATH == oracle.DOMAIN_MATH
    assert prod.DOMAIN_GENERAL == oracle.DOMAIN_GENERAL
    assert prod.DOMAIN_CODE == oracle.DOMAIN_CODE
    assert prod.TIER_FALLBACK == oracle.TIER_FALLBACK
    assert prod.TIER_NGRAM == oracle.TIER_NGRAM
    assert prod.TIER_DRAFT_1B == oracle.TIER_DRAFT_1B
    assert prod.TIER_DRAFT_4B == oracle.TIER_DRAFT_4B
    assert prod.TIER_NAMES == oracle.TIER_NAMES
    assert prod.DOMAIN_NAMES == oracle.DOMAIN_NAMES


# ------------------------------------------------------------------ 纯函数

def test_p_step_ms_match() -> None:
    for k in range(0, 17):
        for t_base in (3.9, 4.5, 5.0):
            assert prod.p_step_ms(k, t_base) == oracle.p_step_ms(k, t_base)


def test_tau_of_match() -> None:
    for alpha in (0.0, 0.2, 0.35, 0.5, 0.7, 0.85, 0.95, 1.0):
        for k in range(0, 17):
            assert prod.tau_of(alpha, k) == oracle.tau_of(alpha, k)


def test_tps_match() -> None:
    for alpha in (0.2, 0.5, 0.7, 0.85):
        for k in range(0, 10):
            for t_base in (4.5, 5.2):
                assert prod.tps(alpha, k, t_base) == oracle.tps(alpha, k, t_base)


def test_best_k_match() -> None:
    for alpha in (0.0, 0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.85, 0.95, 1.0):
        for cap in range(0, 10):
            for t_base in (4.5, 5.2):
                assert prod.best_k(alpha, cap, t_base) == oracle.best_k(
                    alpha, cap, t_base
                )


def test_select_tier_match() -> None:
    for domain in (0, 1, 2, 99):
        for alpha in (0.0, 0.2, 0.34, 0.35, 0.5, 0.79, 0.8, 0.85, 1.0):
            for cap_hit in (False, True):
                assert prod.select_tier(domain, alpha, cap_hit) == oracle.select_tier(
                    domain, alpha, cap_hit
                )


def test_batch_k_match() -> None:
    cases = [
        [],
        [0],
        [5],
        [3, 6, 8],
        [8, 6, 3],
        [2, 3],
        [4, 4, 4],
        [1, 0, 9],
        [6, 5, 4, 3, 2, 1],
    ]
    for ks in cases:
        assert prod.batch_k(ks) == oracle.batch_k(ks)


# ------------------------------------------------------------------ DraftPolicy 轨迹

def _trajectory(policy, script):
    """跑一段脚本，把每一步的可观测状态抓下来。"""
    out = []
    for op in script:
        kind = op[0]
        if kind == "record":
            _, tier, domain, pos, acc, drafted, step_ms = op
            policy.record(tier, domain, pos, acc, drafted, step_ms)
        elif kind == "advance":
            policy.advance(op[1])
        elif kind == "k_for":
            _, tier, domain, pos = op
            out.append(("k", policy.k_for(tier, domain, pos)))
        # 每步都记录可观测状态
        out.append(
            (
                "state",
                policy.tick,
                policy.t_base,
                policy.alpha_of(1, 1, 0),
                policy.in_cooldown(1, 1, 0),
            )
        )
    return out


def test_draft_policy_trajectory_match() -> None:
    script = [
        ("record", 2, 1, 0, 3, 4, 4.5),
        ("k_for", 2, 1, 0),
        ("record", 2, 1, 0, 0, 4, 4.6),
        ("k_for", 2, 1, 0),
        ("record", 2, 1, 0, 0, 4, 4.7),
        ("k_for", 2, 1, 0),
        ("record", 2, 1, 0, 0, 4, 4.8),   # 3 连低 → 冷却
        ("advance", 5),
        ("k_for", 2, 1, 0),               # 冷却中 → 0
        ("advance", 30),
        ("k_for", 2, 1, 0),               # 冷却结束
        ("record", 3, 2, 1, 7, 8, 5.1),
        ("k_for", 3, 2, 1),
    ]
    p = prod.DraftPolicy()
    o = oracle.DraftPolicy()
    assert _trajectory(p, script) == _trajectory(o, script)


def test_draft_policy_fresh_state_match() -> None:
    for t_base in (4.5, 5.0):
        p = prod.DraftPolicy(t_base=t_base)
        o = oracle.DraftPolicy(t_base=t_base)
        for tier in range(4):
            for domain in range(3):
                for pos in range(4):
                    assert p.alpha_of(tier, domain, pos) == o.alpha_of(
                        tier, domain, pos
                    )
                    assert p.in_cooldown(tier, domain, pos) == o.in_cooldown(
                        tier, domain, pos
                    )
                    assert p.k_for(tier, domain, pos) == o.k_for(
                        tier, domain, pos
                    )


# ------------------------------------------------------------------ NgramIndex

def test_ngram_propose_match() -> None:
    seqs = [
        [1, 2, 3],
        [4, 1, 2, 3],
        [5, 5, 5, 5],
        [1, 2, 5],
        [4, 2, 3],
        list(range(20)),
    ]
    for order in (1, 2, 3, 4):
        p = prod.NgramIndex(order=order)
        o = oracle.NgramIndex(order=order)
        for s in seqs:
            p.add(s)
            o.add(s)
        for hist in ([1], [1, 2], [2], [5, 5], [], [19], [4, 2]):
            for k in (0, 1, 2, 3, 5):
                assert p.propose(hist, k) == o.propose(hist, k), (
                    order,
                    hist,
                    k,
                )


def test_ngram_longest_suffix_preference() -> None:
    """与 Aether 的 longest_suffix 用例同构：最长后缀优先于仅 unigram。"""
    idx = prod.NgramIndex(order=2)
    idx.add([1, 2, 5])
    idx.add([4, 2, 3])
    # history=[1,2] 命中 bigram(1,2)->5；若退化只看 unigram(2)->{5:1,3:1} 会得小 id 3。
    assert idx.propose([1, 2], 1) == [5]


# ------------------------------------------------------------------ 生产专属辅助

def test_bucket_position() -> None:
    assert prod.bucket_position(0) == 0
    assert prod.bucket_position(1) == 0
    assert prod.bucket_position(3) == 0
    assert prod.bucket_position(4) == 1
    assert prod.bucket_position(7) == 1
    assert prod.bucket_position(8) == 2
    assert prod.bucket_position(12) == 3
    assert prod.bucket_position(100) == 3     # 并入最后一桶
    with pytest.raises(ValueError):
        prod.bucket_position(0, bucket=0)
    with pytest.raises(ValueError):
        prod.bucket_position(0, max_buckets=0)
