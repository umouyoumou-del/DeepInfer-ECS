"""``DraftModel`` 的判据：cache 正确性 + 端到端无偏性。

这组用例针对的是三类**静默**错误：

1. cache 增量喂 token 时的位置/长度错位 —— 不报错，只是 RoPE 用错位置，
   输出慢慢变差。判据是把增量路径与"整段重算"逐位对拍。
2. 验证后没有把 cache 截断回已确认前缀 —— 不报错，草稿模型继续在已被否决的
   上下文上续写，接受率悄悄掉。
3. 草稿侧 $q$ 与验证侧 $p$ 不同参 —— 不报错，输出有偏。

第 3 条只能靠统计判据抓：真草稿模型的 $q \\ne p$，跑完整条链之后，链首
token 的频率必须仍收敛到 $p$。
"""

from __future__ import annotations

import copy

import pytest
import torch

from deepinfer.attrdict import AttrDict
from deepinfer.engine.draft_model import DraftModel
from deepinfer.engine.spec_sample import SeededRng, filtered_probs, sample_chain_two_dist
from deepinfer.model_executor.models.qwen2 import Qwen2ForCausalLM

_SAMPLING: dict[str, float | int] = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
_VOCAB = 64
_BUDGET = 4  # 草稿位数
_LIMIT = _BUDGET + 1  # sample_chain_two_dist 的 budget 是返回长度上限（含 bonus）


def _tiny_cfg(vocab_size: int = _VOCAB) -> AttrDict:
    """两层的同构 Qwen2。结构真不真不重要，import 到的必须是生产那份前向代码。"""

    return AttrDict(
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=vocab_size,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=True,
        attention_dropout=0.0,
        hidden_act="silu",
        # 不 tie：下面要单独放大 lm_head 让分布有起伏，tie 着会把 embedding 一起放大
        tie_word_embeddings=False,
        use_sliding_window=False,
        sliding_window=None,
        window_size=(-1, -1),
    )


def _build(seed: int, *, sharpen: float = 1.0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(_tiny_cfg()).eval().requires_grad_(False)
    if sharpen != 1.0:
        with torch.no_grad():
            model.lm_head.weight.mul_(sharpen)
    return model


def _perturb(model: Qwen2ForCausalLM, *, scale: float, seed: int) -> Qwen2ForCausalLM:
    """复制权重后再整体加噪：让 $q$ 与 $p$ "接近但不相同"。

    真草稿模型的处境正是如此——蒸馏自目标模型，分布形状相似但不等。用两个
    独立随机初始化的模型会得到 $\\sum\\min(p,q) \\approx 0$，接受率退化成 0，
    残差重采样成了唯一路径，用例就测不到接受分支了。
    """

    clone = copy.deepcopy(model)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in clone.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(noise * scale * float(parameter.std()))
    return clone


def _recompute_probs(
    model: Qwen2ForCausalLM,
    prefix: list[int],
    draft_tokens: list[int],
    sampling: dict[str, float | int] = _SAMPLING,
) -> list[torch.Tensor]:
    """独立路径：每个位置都把 ``prefix + 草稿前缀`` 整段重算一遍，不碰任何 cache。

    故意做成 $O(n^2)$：它的价值就在于与增量路径**没有共享状态**，否则两边
    错在同一处也照样"对得上"。
    """

    probs: list[torch.Tensor] = []
    seq = list(prefix)
    for token in draft_tokens:
        logits = model.forward_logits(torch.tensor([seq]))
        probs.append(filtered_probs(logits[0, -1], **sampling))  # type: ignore[arg-type]
        seq.append(int(token))
    return probs


def _assert_close_chain(
    actual: list[torch.Tensor],
    expected: list[torch.Tensor],
    *,
    label: str,
) -> None:
    assert len(actual) == len(expected)
    for index, (got, want) in enumerate(zip(actual, expected)):
        torch.testing.assert_close(
            got, want, atol=1e-6, rtol=1e-6, msg=f"{label} 第 {index} 位 q 与整段重算不一致"
        )


# --------------------------------------------------------------------------
# 1. 形状与自洽
# --------------------------------------------------------------------------


def test_proposal_shapes_and_support() -> None:
    model = _build(11)
    draft = DraftModel(model, num_speculative_tokens=4, seed=7)

    proposal = draft.propose([1, 2, 3, 4])

    assert len(proposal) == 4
    assert len(proposal.tokens) == len(proposal.probs) == 4
    for token, q in zip(proposal.tokens, proposal.probs):
        assert q.shape == (_VOCAB,), f"q 应当是整条词表分布，实际 {tuple(q.shape)}"
        assert abs(float(q.sum()) - 1.0) < 1e-5
        assert 0 <= token < _VOCAB
        # 不变量：草稿 token 必须落在自己那条 q 的支撑集里。
        # 破了它，验证侧 p_d/q_d 的分母就是 0。
        assert float(q[token]) > 0.0, f"token {token} 不在 q 的支撑集内"


def test_proposal_first_distribution_matches_uncached_forward() -> None:
    """``propose`` 的第一条 $q$ 必须等于"整段前缀一次前向"的最后一行。"""

    model = _build(13)
    prefix = [5, 9, 2, 17, 3]
    draft = DraftModel(model, num_speculative_tokens=3, seed=17)

    proposal = draft.propose(prefix)

    logits = model.forward_logits(torch.tensor([prefix]))
    expected = filtered_probs(logits[0, -1], **_SAMPLING)  # type: ignore[arg-type]
    torch.testing.assert_close(proposal.probs[0], expected, atol=1e-6, rtol=1e-6)


def test_proposal_honours_non_default_sampling_kwargs() -> None:
    """带 top_p / 温度时，$q$ 与重算一致 —— 顺带证明参数确实传到了 ``filtered_probs``。"""

    model = _build(19)
    prefix = [7, 3, 8]
    sampling = {"temperature": 0.8, "top_p": 0.9, "top_k": 8}
    draft = DraftModel(
        model,
        num_speculative_tokens=4,
        temperature=0.8,
        top_p=0.9,
        top_k=8,
        seed=23,
    )

    proposal = draft.propose(prefix)

    expected = _recompute_probs(model, prefix, proposal.tokens, sampling)
    _assert_close_chain(proposal.probs, expected, label="非默认采样参数")
    # top_p=0.9 / top_k=8 之后支撑集应当明显收窄，否则说明截断没生效
    assert float((proposal.probs[0] > 0).sum()) <= 8


# --------------------------------------------------------------------------
# 2. KV cache：增量 == 整段重算；截断 == 重算
# --------------------------------------------------------------------------


def test_draft_chain_matches_full_recompute() -> None:
    """KV cache 是前缀的纯函数：增量喂 $d_i$ 得到的 $q_i$ 必须与整段重算逐位相等。"""

    model = _build(23)
    prefix = [5, 9, 2, 17, 3]
    draft = DraftModel(model, num_speculative_tokens=6, seed=29)

    proposal = draft.propose(prefix)

    expected = _recompute_probs(model, prefix, proposal.tokens)
    _assert_close_chain(proposal.probs, expected, label="增量 cache")


def test_repeated_propose_without_sync_grows_correctly() -> None:
    """连着两轮 propose、中间不 sync：cache 与 ``_last_logits`` 指针要自洽。"""

    model = _build(31)
    prefix = [3, 1, 4, 1, 5, 9]
    draft = DraftModel(model, num_speculative_tokens=3, seed=37)

    first = draft.propose(prefix)
    # 全部接受（含 bonus 时调用方会多一位，这里只续草稿位来压 cache 的边界）
    second = draft.propose(prefix + first.tokens)

    expected = _recompute_probs(model, prefix + first.tokens, second.tokens)
    _assert_close_chain(second.probs, expected, label="连续 propose")


def test_truncation_after_rollback_matches_full_recompute() -> None:
    """验证只前进 2 位、cache 里还有 4 位草稿，必须砍回去再续 —— 逐位对拍。"""

    model = _build(41)
    prefix = [4, 8, 15, 16, 23, 42, 7, 6]
    draft = DraftModel(model, num_speculative_tokens=4, seed=43)

    draft.propose(prefix)
    assert draft.cache_length > 3, "前置条件：cache 里应当还有草稿位"

    rolled_back = prefix[:3]
    draft.sync(rolled_back)
    assert draft.cache_length == 3

    proposal = draft.propose(rolled_back)

    expected = _recompute_probs(model, rolled_back, proposal.tokens)
    _assert_close_chain(proposal.probs, expected, label="截断回滚后")


def test_sync_is_idempotent_and_extends_by_delta() -> None:
    model = _build(47)
    prefix = [2, 4, 6]
    draft = DraftModel(model, num_speculative_tokens=3, seed=53)

    draft.sync(prefix)
    draft.sync(prefix)  # 重复 sync 不该重复喂
    assert draft.cache_length == 3

    proposal = draft.propose(prefix)

    expected = _recompute_probs(model, prefix, proposal.tokens)
    _assert_close_chain(proposal.probs, expected, label="幂等 sync 后")


def test_reset_clears_cache_but_not_rng() -> None:
    """``reset`` 只清 cache 与缓存 logits；随机源继续前进（重播种会让每轮草稿相同）。"""

    model = _build(59)
    draft = DraftModel(model, num_speculative_tokens=3, seed=61)

    draft.propose([1, 2, 3, 4])
    assert draft.cache_length > 0

    draft.reset()
    assert draft.cache_length == 0

    proposal = draft.propose([7, 8])
    expected = _recompute_probs(model, [7, 8], proposal.tokens)
    _assert_close_chain(proposal.probs, expected, label="reset 后")


# --------------------------------------------------------------------------
# 3. 参数校验
# --------------------------------------------------------------------------


def test_invalid_arguments_raise() -> None:
    model = _build(67)
    draft = DraftModel(model, num_speculative_tokens=2, seed=71)

    with pytest.raises(ValueError, match="至少一个 token"):
        draft.propose([])
    with pytest.raises(ValueError, match="budget 至少为 1"):
        draft.propose([1], budget=0)
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        DraftModel(model, num_speculative_tokens=0)
    with pytest.raises(ValueError, match="top_p"):
        DraftModel(model, top_p=0.0)


# --------------------------------------------------------------------------
# 4. 端到端：全接受路径 与 无偏性
# --------------------------------------------------------------------------


class _TargetSide:
    """目标侧的最小封装：cache 长度恒等于"已确认前缀长度"。

    验证阶段必须把草稿位喂进目标 cache 才能算出 $p_1 \\dots p_n$，但这些草稿位
    中未通过验证的部分属于"没发生过的未来"。若不截掉，下一轮补喂的 delta 会
    被追加在废弃草稿位之后，position 整体错位——RoPE 用错位置不报错，只是让
    $p$ 慢慢偏离 $q$，表现成"接受率莫名其妙下降"。

    这条纪律与 :meth:`DraftModel._align` 是**同一条**，两边都得守。此处刻意
    自己实现而不去调私有方法：判据要能独立失效，否则生产代码错在哪，对拍就
    跟着错在哪。
    """

    def __init__(self, model: Qwen2ForCausalLM) -> None:
        self._model = model
        self._cache = model.new_kv_cache()

    @property
    def length(self) -> int:
        lengths = {c.sequence_length for c in self._cache if c is not None}
        return 0 if not lengths else int(next(iter(lengths)))

    def truncate(self, length: int) -> None:
        """砍到 ``length`` 位；不长于 ``length`` 时什么都不做（幂等）。"""

        if length >= self.length:
            return
        for cache in self._cache:
            if cache is None:
                continue
            if length <= 0:
                cache.key = None
                cache.value = None
                continue
            cache.key = cache.key[:, :, :length, :].contiguous()
            cache.value = cache.value[:, :, :length, :].contiguous()

    def feed(self, tokens: list[int]) -> torch.Tensor:
        """追加一段 token，返回 ``[1, len, vocab]`` 的 logits。"""

        if not tokens:
            raise AssertionError("feed 收到空 delta：调用方的 cache 对齐已经错了")
        ids = torch.tensor([tokens], dtype=torch.long)
        return self._model.forward_logits(ids, kv_cache=self._cache)


def test_identical_draft_and_target_accept_every_position() -> None:
    """草稿与目标同权重时 $q = p$，接受概率恒为 1，一位都不该拒。

    这条钉死的是"接线"：$q$ 与 $p$ 用的是同一份参数、同一个位置。
    连续多轮跑，两边的 cache 各自增长，验证 bonus 位与下一轮起点分布接得上。
    """

    model = _build(73, sharpen=3.0)
    draft = DraftModel(model, num_speculative_tokens=_BUDGET, seed=79)
    rng = SeededRng(83)
    target = _TargetSide(model)

    committed = [3, 1, 4, 1, 5]

    for round_index in range(12):
        proposal = draft.propose(committed)

        # 目标侧先砍掉上一轮验证残留的草稿位，再把 cache 补到"已确认前缀全覆盖"。
        # 每轮只差最后几位：上一轮的 bonus 位当时还没产生，所以至少要补 1 位。
        target.truncate(len(committed))
        logits = target.feed(committed[target.length :])
        assert target.length == len(committed), "目标侧 cache 必须与已确认前缀等长"
        target_probs = [filtered_probs(logits[0, -1], **_SAMPLING)]  # type: ignore[arg-type]

        for token in proposal.tokens:
            logits = target.feed([token])
            target_probs.append(filtered_probs(logits[0, -1], **_SAMPLING))  # type: ignore[arg-type]

        tokens, accepted = sample_chain_two_dist(
            proposal.tokens, proposal.probs, target_probs, budget=_LIMIT, rng=rng
        )

        assert accepted == _BUDGET, f"第 {round_index} 轮 q == p 却拒了 {_BUDGET - accepted} 位"
        assert tokens[:_BUDGET] == proposal.tokens
        assert len(tokens) == _LIMIT, "全接受时必须补 bonus（budget 是含 bonus 的上限）"

        committed.extend(tokens)


def test_end_to_end_loop_is_unbiased_with_mismatched_draft() -> None:
    """$q \\ne p$ 时，链首 token 的频率必须仍收敛到 $p$。

    这是形态 C 唯一不可省的判据：草稿前向、$q$ 传递、接受判定、残差重采样、
    cache 截断五段全在这条链上，任何一处写错都会让分布偏移，而**不会报错**。
    """

    target = _build(101, sharpen=3.0)
    # 真草稿模型的处境：蒸馏自目标模型，形状相近但不等（scale 由探针标定，
    # 使接受率落在 0.5 附近——接受与拒绝两条路径都被真实走到）。
    draft_model = _perturb(target, scale=0.35, seed=202)
    draft = DraftModel(draft_model, num_speculative_tokens=_BUDGET, seed=303)
    rng = SeededRng(404)
    prefix = [11, 22, 33]

    logits = target.forward_logits(torch.tensor([prefix]))
    p = filtered_probs(logits[0, -1], **_SAMPLING)  # type: ignore[arg-type]
    # 分布必须有起伏：p 近似均匀时"无偏"是白送的，p 近似 δ 时残差只有唯一落点，
    # 同样白送。两条边界都钉住，免得有人调参把用例调成空壳。
    assert 0.15 < float(p.max()) < 0.45, f"目标分布形状不合适，p.max={float(p.max()):.3f}"

    trials = 1500
    counts = torch.zeros(int(p.numel()), dtype=torch.float64)
    total_accepted = 0

    for _ in range(trials):
        draft.reset()
        proposal = draft.propose(prefix)

        target_cache = target.new_kv_cache()
        logits = target.forward_logits(torch.tensor([prefix]), kv_cache=target_cache)
        target_probs = [filtered_probs(logits[0, -1], **_SAMPLING)]  # type: ignore[arg-type]
        for token in proposal.tokens:
            logits = target.forward_logits(
                torch.tensor([[token]]), kv_cache=target_cache
            )
            target_probs.append(filtered_probs(logits[0, -1], **_SAMPLING))  # type: ignore[arg-type]

        tokens, accepted = sample_chain_two_dist(
            proposal.tokens, proposal.probs, target_probs, budget=_LIMIT, rng=rng
        )
        counts[tokens[0]] += 1
        total_accepted += accepted

    frequency = counts / trials
    deviation = float((frequency - p.double()).abs().max())

    # 两条路径都必须真的被走到，否则"无偏"可能只是没触发残差重采样。
    assert 0 < total_accepted < _BUDGET * trials, (
        f"接受数 {total_accepted} 落在退化区间，用例失去区分度"
    )
    # 1500 次、p.max≈0.29 时单格标准差 ≈0.012，阈值 0.06 约等于 5σ。
    # 真正的接错（q 取错位置、cache 错位、p 用错位置）会让分布整体偏移，
    # 量级远大于此。
    assert deviation < 0.06, f"链首分布偏离 p 达 {deviation:.4f}（{trials} 次）"
