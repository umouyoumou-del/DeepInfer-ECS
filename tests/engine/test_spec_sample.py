"""Speculative sampling must stay unbiased and must stop instead of guessing.

三条判据各对应一类会**静默出错**的写法：

1. ``filtered_probs`` 与 ``apps.runtime._sample`` 不同源 —— 验证用的 $p$ 与真正
   落盘的 token 不是同一个分布，接受率统计系统性偏移，看不出异常。
2. ``draft_probs`` 缺位时退化成 $\\delta$ —— 双分布悄悄变单分布，输出有偏。
3. 停手后仍补 bonus —— 没验证过的 token 被算成已验证，接受率虚高。

第 2、3 条都不会抛异常，只会让数字好看。所以这里的用例是回归闸门，
不是覆盖率填充。
"""

from __future__ import annotations

import pytest
import torch

from deepinfer.engine.spec_sample import (
    SeededRng,
    TorchRng,
    accepted_and_bonus,
    acceptance_probability,
    filtered_probs,
    residual_distribution,
    sample_chain,
    sample_chain_two_dist,
)

VOCAB = 8


def _logits() -> torch.Tensor:
    return torch.tensor([1.2, -0.4, 3.1, 0.8, 0.0, -1.5, 2.2, 0.3], dtype=torch.float32)


def _dist(values: list[float]) -> torch.Tensor:
    tensor = torch.tensor(values, dtype=torch.float32)
    return tensor / tensor.sum()


# --------------------------------------------------------------------------
# 1. filtered_probs 必须与生产采样器同源
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("temperature", "top_p", "top_k"),
    [
        (1.0, 1.0, 0),
        (0.7, 0.9, 0),
        (1.0, 1.0, 3),
        (1.4, 0.85, 5),
        (0.5, 0.6, 0),
        (2.0, 1.0, 2),
    ],
)
def test_filtered_probs_is_byte_equivalent_to_runtime_sample(
    temperature: float, top_p: float, top_k: int
) -> None:
    """同一 seed 下，两条路径必须给出同一个 token。

    ``torch.multinomial`` 给定 seed 是确定性的，所以这不是统计对拍而是逐例
    相等：只要 ``filtered_probs`` 算出的 $p$ 与 ``_sample`` 内部的 $p$ 有任何一位
    不同，抽出的下标就会在某个 seed 上分叉。
    """

    from apps.runtime import QwenSm86Runtime

    logits = _logits()
    probs = filtered_probs(logits, temperature=temperature, top_p=top_p, top_k=top_k)
    for seed in range(48):
        torch.manual_seed(seed)
        expected = QwenSm86Runtime._sample(
            None, logits, temperature=temperature, top_p=top_p, top_k=top_k
        )
        torch.manual_seed(seed)
        actual = int(torch.multinomial(probs, 1).item())
        assert actual == expected, (
            f"seed={seed} temperature={temperature} top_p={top_p} top_k={top_k}"
        )


def test_filtered_probs_greedy_returns_one_hot_and_ignores_truncation() -> None:
    logits = _logits()
    probs = filtered_probs(logits, temperature=0.0, top_p=0.01, top_k=1)
    assert probs.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert probs[2].item() == pytest.approx(1.0)

    # top_p / top_k 再极端也不该改变贪心的结果
    loose = filtered_probs(logits, temperature=0.0, top_p=1.0, top_k=0)
    assert torch.equal(probs, loose)


def test_filtered_probs_top_k_and_top_p_truncate() -> None:
    logits = _logits()

    top_k = filtered_probs(logits, temperature=1.0, top_p=1.0, top_k=2)
    kept = [index for index, value in enumerate(top_k.tolist()) if value > 0.0]
    assert kept == [2, 6], "top_k=2 应只留最大的两位"

    tight = filtered_probs(logits, temperature=1.0, top_p=0.5, top_k=0)
    survivors = [index for index, value in enumerate(tight.tolist()) if value > 0.0]
    assert survivors == [2], "top_p=0.5 时最大的一位已超过累计 0.5，至少要保留它"
    assert float(tight.sum().item()) == pytest.approx(1.0)

    # 归一化必须严格成立，否则下游 residual 的分母不对
    for probs in (top_k, tight):
        assert float(probs.sum().item()) == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------
# 2. 单分布链：全接受补 bonus，拒绝则从修正分布重采样
# --------------------------------------------------------------------------


def test_sample_chain_appends_bonus_after_full_acceptance() -> None:
    p = _dist([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tokens, accepted = sample_chain([2, 2], [p, p, p], budget=3, rng=SeededRng(11))

    assert accepted == 2
    assert len(tokens) == 3, "全接受且预算未满时应补一个 bonus"
    assert tokens[:2] == [2, 2]
    assert tokens[2] == 2, "bonus 取自 probs[2]，此处仍是 one-hot(2)"


def test_sample_chain_rejects_and_resamples_from_residual() -> None:
    """草稿 token 在 $p$ 下概率为 0，必然被拒，且修正分布只能落在有效位上。"""

    p = _dist([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tokens, accepted = sample_chain([2], [p], budget=1, rng=SeededRng(13))

    assert accepted == 0
    assert len(tokens) == 1
    assert tokens[0] == 0, "残差分布 clamp(p - δ_2) 归一化后只剩 token 0"


def test_sample_chain_does_not_append_bonus_after_stop() -> None:
    """草稿比 target 分布长时，多出来的草稿位验不了，不能凭空补 token。"""

    p = _dist([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tokens, accepted = sample_chain([2, 2, 2], [p], budget=3, rng=SeededRng(17))

    assert accepted == 1
    assert tokens == [2], "只有一位可验证，且 probs 已用尽，无 bonus 可补"


def test_accepted_and_bonus_stops_at_first_mismatch() -> None:
    picks = [5, 5, 9, 9]

    tokens, accepted = accepted_and_bonus([5, 5, 7], picks, budget=4)
    assert accepted == 2
    assert tokens == [5, 5, 9], "首个不符处取 picks[2] 作为 bonus，其后全部丢弃"

    tokens, accepted = accepted_and_bonus([5, 5, 9], picks, budget=3)
    assert accepted == 3
    assert tokens == [5, 5, 9], "全部相符且预算已满，不再补 bonus"

    tokens, accepted = accepted_and_bonus([5, 5], picks, budget=4)
    assert accepted == 2
    assert tokens == [5, 5, 9], "草稿用尽但 picks 还有余，补 picks[2]"


# --------------------------------------------------------------------------
# 3. 双分布链：接受率 = 1 − TVD，且输出无偏
# --------------------------------------------------------------------------


def test_two_dist_identical_distributions_always_accept() -> None:
    p = _dist([0.2, 0.2, 0.2, 0.2, 0.1, 0.05, 0.03, 0.02])
    tokens, accepted = sample_chain_two_dist(
        [0, 1, 2], [p, p, p], [p, p, p], budget=3, rng=SeededRng(23)
    )
    assert accepted == 3
    assert tokens == [0, 1, 2]


def test_two_dist_disjoint_distributions_never_accept() -> None:
    """$q$ 与 $p$ 支撑集不相交时 $\\min(1, p/q) = 0$，必然从残差重采样。"""

    q = _dist([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    p = _dist([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    tokens, accepted = sample_chain_two_dist([0], [q], [p], budget=1, rng=SeededRng(29))

    assert accepted == 0
    assert tokens == [4], "残差 clamp(p - q) = p，只能落在 token 4"


def test_two_dist_draft_token_outside_draft_support_is_rejected() -> None:
    """草稿 token 落在 $q$ 的支撑集之外（$q_d = 0$）时，接受概率必须是 0。

    这不是假想情形：草稿 token 由**草稿侧**的采样器产生（温度、top_p、top_k
    可能与验证侧不同），完全可能挑中一个被 $q$ 裁掉的 token。此时 $p_d/q_d$
    是 $p_d/0$，若不用守卫拦下就会变成 inf、再被上限 clamp 成 1.0，结果是
    **无条件接受**——输出朝着 $p$ 里该 token 的概率偏，而且不报任何错。

    上一条 disjoint 用例抓不到这里：它的 $q_0 = 1.0$，走的是正常分支。
    """

    # q 只支撑 {0, 1}，草稿却给出 token 4
    q = _dist([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    p = _dist([0.10, 0.10, 0.20, 0.20, 0.20, 0.10, 0.05, 0.05])

    seen: set[int] = set()
    for seed in range(64):
        tokens, accepted = sample_chain_two_dist([4], [q], [p], budget=1, rng=SeededRng(seed))

        assert accepted == 0, f"q_4 = 0 时不得接受，seed={seed}"
        assert len(tokens) == 1
        seen.add(tokens[0])

    # 拒绝后从 clamp(p - q) 归一化重采样：残差只剩 token 2..7，
    # 且 token 4 只是其中一员（权重 0.20/0.80 = 0.25），不该被钉死。
    assert 0 not in seen and 1 not in seen, "q 有支撑的 token 残差为 0，不该被采到"
    assert len(seen) >= 3, f"重采样分布塌缩了，只出现 {sorted(seen)}"


def test_two_dist_missing_draft_probs_stops_without_bonus() -> None:
    """没有 $q$ 就没有双分布判定。停手，且**不得**补 bonus。"""

    p = _dist([0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.05, 0.05])
    tokens, accepted = sample_chain_two_dist([1, 2], [], [p, p, p], budget=3, rng=SeededRng(31))

    assert accepted == 0
    assert tokens == [], "draft_probs 缺位时必须空手而归，退化成 δ 或补 bonus 都是错"

    # 只缺后面一位时：前面验证过的照常返回，后面停手
    q = _dist([0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.05, 0.05])
    tokens, accepted = sample_chain_two_dist([1, 2], [q], [q, q], budget=3, rng=SeededRng(37))
    assert accepted == 1
    assert tokens == [1], "第 0 位 q==p 必接受，第 1 位无 q 则停手"


def test_two_dist_first_token_is_unbiased() -> None:
    """核心判据：$q \\ne p$ 时，链首 token 的频率必须收敛到 $p$。

    这里是唯一能抓到"残差公式写错"的用例。接受概率写错、残差用 $p$ 而不是
    $\\mathrm{clamp}(p-q)$、或者忘了归一化，都不会抛异常，只会让分布偏一点。
    """

    q = _dist([0.40, 0.25, 0.15, 0.10, 0.06, 0.02, 0.012, 0.008])
    p = _dist([0.10, 0.15, 0.20, 0.25, 0.20, 0.05, 0.03, 0.02])

    trials = 6000
    counts = [0] * VOCAB
    draft_rng = SeededRng(20260101)
    spec_rng = SeededRng(777)
    for _ in range(trials):
        token = draft_rng.categorical(q)
        tokens, _accepted = sample_chain_two_dist([token], [q], [p], budget=1, rng=spec_rng)
        assert len(tokens) == 1
        counts[tokens[0]] += 1

    frequency = torch.tensor(counts, dtype=torch.float64) / trials
    deviation = float((frequency - p.double()).abs().max().item())
    assert deviation < 0.035, f"输出分布偏离 p 达 {deviation:.4f}，拒绝采样实现有偏"


def test_acceptance_probability_matches_measured_accept_rate() -> None:
    """实测接受率应落在 $\\sum \\min(p, q) = 1 - \\mathrm{TVD}(p, q)$ 附近。"""

    q = _dist([0.35, 0.25, 0.15, 0.10, 0.08, 0.04, 0.02, 0.01])
    p = _dist([0.10, 0.15, 0.20, 0.25, 0.15, 0.08, 0.05, 0.02])

    analytic = acceptance_probability(p, q)
    tvd = 0.5 * float((p - q).abs().sum().item())
    assert analytic == pytest.approx(1.0 - tvd, abs=1e-6)

    trials = 6000
    accepted_total = 0
    draft_rng = SeededRng(424242)
    spec_rng = SeededRng(909090)
    for _ in range(trials):
        token = draft_rng.categorical(q)
        _tokens, accepted = sample_chain_two_dist([token], [q], [p], budget=1, rng=spec_rng)
        accepted_total += accepted

    measured = accepted_total / trials
    assert measured == pytest.approx(analytic, abs=0.03), (
        f"实测接受率 {measured:.4f} 与解析值 {analytic:.4f} 不符"
    )


def test_residual_distribution_is_normalised_clamp() -> None:
    p = _dist([0.5, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    q = _dist([0.1, 0.6, 0.2, 0.0, 0.0, 0.0, 0.1, 0.0])

    residual = residual_distribution(p, q)
    expected = torch.clamp(p - q, min=0.0)
    expected = expected / expected.sum()
    assert torch.allclose(residual, expected, atol=1e-6)
    assert float(residual.sum().item()) == pytest.approx(1.0, abs=1e-6)

    # 全零残差退回 p 归一化，不能返回全零
    fallback = residual_distribution(p, p)
    assert float(fallback.sum().item()) == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------
# 4. 随机源本身
# --------------------------------------------------------------------------


def test_seeded_rng_reproduces_and_torch_rng_honours_seed() -> None:
    left = [SeededRng(99).uniform() for _ in range(3)]
    right = [SeededRng(99).uniform() for _ in range(3)]
    assert left == right, "同 seed 必须复现"

    first = [TorchRng("cpu", seed=7).categorical(_dist([0.1] * 8)) for _ in range(4)]
    second = [TorchRng("cpu", seed=7).categorical(_dist([0.1] * 8)) for _ in range(4)]
    assert first == second, "TorchRng 传 seed 时必须显式播种"


def test_seeded_rng_categorical_absorbs_float_residue() -> None:
    rng = SeededRng(5)
    skewed = _dist([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    draws = {rng.categorical(skewed) for _ in range(200)}
    assert draws <= {0, 1}, "零概率位永远不能被采到"
    assert draws == {0, 1}, "两位各半，200 次应当都出现"
