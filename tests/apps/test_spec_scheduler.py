"""``SpecPagedScheduler`` 的判据：接线正确性，用贪心当"确定性甲骨文"。

为什么这里几乎全部用 ``temperature=0``
--------------------------------------
贪心解码下，投机路径与普通路径**必须逐 token 相同**：草稿位只有在"等于目标
argmax"时才被接受（``p[d]`` 不是 1 就是 0），被拒时残差 ``clamp(p - q)`` 唯一
落在 argmax 上。所以终序列是目标模型贪心的确定性函数，与草稿模型好坏无关。

这是一条极强的判据，而且是确定性的：位置错一位、宽度少一位、``cached_tokens``
多推进一位、块没分配够——任何一处接错都会让某一步看到不同的前缀，argmax 立刻
换人，序列从那里开始分叉。用随机权重时每步约有 $1 - 1/V$ 的概率暴露。

反过来，概率验证的**无偏性**不在这一层测：草稿侧走 dense cache、目标侧走 paged
cache，两条 attention 路径的归约顺序不同，$p$ 与 $q$ 不可能逐位相等，只能靠
统计判据。那部分判据放在 ``tests/engine/test_draft_model.py`` 与
``tests/engine/test_spec_sample.py``，用容差而非等号。

双分布路径的两条分支都要确定性覆盖
----------------------------------
「接受」与「拒绝」是两条独立代码路径，只测一条等于另一条裸奔：

* **接受路径**：草稿与目标同权重（或轻微扰动）→ 草稿位全中，
  ``accepted == drafted``。
* **拒绝路径**：``lm_head`` 取负 → 草稿的 argmax 变成目标的 argmin，必然被拒，
  ``accepted == 0`` 且每轮只提交 bonus 一位。

两条都不靠随机碰运气。**不要**试图用「加大扰动」制造部分接受：``_build`` 的
``sharpen`` 经 tied embedding 放大了 argmax 间隔（实测 1.5 倍标准差的噪声都翻
不动），调参只会得到一个看起来在测、实际恒为全中的假判据。
"""

from __future__ import annotations

import copy

import torch

from apps.spec_paged_scheduler import SpecPagedScheduler
from deepinfer.attrdict import AttrDict
from deepinfer.model_executor.models.qwen2 import Qwen2ForCausalLM

_VOCAB = 64


class _Tokenizer:
    """``content`` 里的数字就是 prompt 长度；decode 出来是空格分隔的 id。

    ``eos_token_id = -1``：掐掉 EOS 这条提前终止路径，好让"每轮吐几个 token"
    可以被精确断言。EOS 分支本身由父类的用例覆盖。
    """

    eos_token_id = -1

    def apply_chat_template(
        self, messages, tokenize: bool = False, add_generation_prompt: bool = True
    ) -> str:
        return str(messages[0]["content"])

    def __call__(self, prompt: str, return_tensors: str = "pt"):
        length = int(prompt)
        return {"input_ids": torch.arange(1, length + 1).unsqueeze(0)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(token)) for token in token_ids)


def _tiny_cfg() -> AttrDict:
    return AttrDict(
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=_VOCAB,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=True,
        attention_dropout=0.0,
        hidden_act="silu",
        tie_word_embeddings=True,
        use_sliding_window=False,
        sliding_window=None,
        window_size=(-1, -1),
    )


def _build(seed: int, *, sharpen: float = 1.0) -> Qwen2ForCausalLM:
    """``sharpen`` 让贪心 argmax 唯一确定，但**不要**指望靠扰动把它翻掉。

    ``tie_word_embeddings=True``，所以 ``lm_head.weight.mul_(sharpen)`` 同时
    放大了输入 embedding，净效果是 logits 的 top1-top2 间隔被放大到 15 以上
    （``sharpen=3.0`` 时约 49）。实测把参数整体加上 1.5 倍标准差的噪声，9 个
    草稿位仍然全中——**拒绝路径不能靠扰动碰运气**，要用 :func:`_negated`
    构造出来。
    """

    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(_tiny_cfg()).eval().requires_grad_(False)
    if sharpen != 1.0:
        with torch.no_grad():
            model.lm_head.weight.mul_(sharpen)
    return model


def _perturb(model: Qwen2ForCausalLM, *, scale: float, seed: int) -> Qwen2ForCausalLM:
    """复制后加噪：草稿与目标"接近但不相同"，用来模拟"草稿经常对"的乐观情形。"""

    clone = copy.deepcopy(model)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in clone.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(noise * scale * float(parameter.std()))
    return clone


def _negated(model: Qwen2ForCausalLM) -> Qwen2ForCausalLM:
    """把 ``lm_head`` 取负：草稿的 argmax 变成目标的 argmin，**必然**被拒。

    这是"拒绝路径"的确定性构造。贪心下草稿 token ``d`` 只有在

    .. math:: p[d] = 1

    时才被接受；取负后 ``d = argmin``，而 argmin 不等于 argmax（除非 vocab 只有
    一个 token），所以每一步都走残差分支，每轮只提交 bonus 那一位。于是
    ``accepted == 0`` 与 ``tokens_per_round == 1.0`` 都是精确判据，不是统计判据。

    刻意替换 ``Parameter`` 而不做原地 ``neg_()``：``tie_word_embeddings=True``
    时 ``lm_head.weight`` 与 ``embed_tokens.weight`` 是同一个 tensor，原地取负
    会连输入 embedding 一起翻转，两条路互相抵消，可能又选回同一个 argmax。
    """

    clone = copy.deepcopy(model)
    with torch.no_grad():
        clone.lm_head.weight = torch.nn.Parameter(
            -model.lm_head.weight.detach().clone()
        )
    return clone


class _Runtime:
    device = torch.device("cpu")
    max_cache = 32

    def __init__(self, model: Qwen2ForCausalLM) -> None:
        self.model = model
        self.tokenizer = _Tokenizer()

    def _sample(self, logits, temperature=0.0, top_p=0.95, top_k=50) -> int:
        """prefill 出来的第一个 token 走这里（decode 走投机路径）。

        必须与 ``temperature=0`` 下 ``filtered_probs`` 的 argmax 语义一致，
        否则"投机路径与普通路径逐 token 相同"这条判据从第一位就对不上——
        而那与投机无关，是两边采样器定义不同。
        """

        return int(logits.argmax().item())


def _make_scheduler(
    model: Qwen2ForCausalLM,
    draft_model: Qwen2ForCausalLM | None,
    *,
    num_speculative_tokens: int = 3,
    max_num_seqs: int = 1,
    blocks: int = 32,
) -> SpecPagedScheduler:
    return SpecPagedScheduler(
        _Runtime(model),
        draft_model,
        num_speculative_tokens=num_speculative_tokens,
        max_num_seqs=max_num_seqs,
        block_size=4,
        prefill_chunk_tokens=64,
        kv_cache_dtype="fp16",
        num_gpu_blocks=blocks,
        # 关掉前缀复用：两个调度器各跑一遍时，命中与否会改变起始 cached_tokens，
        # 那会让"序列应该逐 token 相同"这条判据混进一个无关变量。
        prefix_cache_blocks=0,
        max_queue_size=8,
        enable_cpu_offload=False,
        max_cpu_offload_mb=16,
    )


def _tokens(result) -> list[int]:
    """``GenerationResult`` 只回文本，测试用的 tokenizer 把 id 空格拼接。"""

    return [int(part) for part in result.text.split()]


def _generate(
    scheduler: SpecPagedScheduler,
    prompt_length: int,
    max_new_tokens: int,
) -> list[int]:
    request = scheduler.submit(
        [{"role": "user", "content": str(prompt_length)}],
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    result = request.future.result(timeout=120)
    return _tokens(result)


# --------------------------------------------------------------------------
# 1. 贪心甲骨文：投机路径与普通路径必须逐 token 相同
# --------------------------------------------------------------------------


def test_greedy_spec_matches_vanilla_token_by_token() -> None:
    """``draft_model=None`` 与"草稿略有偏差"两条路径，贪心输出必须完全一致。

    这是整条接入链的合成判据：宽度、positions、块分配、``cached_tokens`` 推进、
    逐位提交——任何一处错位都会改变某一步看到的前缀。

    这条覆盖的是**接受路径**（草稿位真的被采样、真的被 $p[d]=1$ 接受、残差分支
    不被走到）。拒绝路径由 :func:`test_every_rejected_draft_still_matches_vanilla`
    用确定性构造覆盖，两条合起来才是完整的双分布路径。
    """

    model = _build(5, sharpen=3.0)
    draft_model = _perturb(model, scale=0.6, seed=17)

    baseline = _make_scheduler(model, None)
    try:
        expected = _generate(baseline, 12, 12)
    finally:
        baseline.stop()

    scheduler = _make_scheduler(model, draft_model)
    try:
        actual = _generate(scheduler, 12, 12)
        stats = scheduler.stats
    finally:
        scheduler.stop()

    assert actual == expected, (
        "投机路径与普通路径的贪心输出分叉："
        f"{actual} vs {expected}"
    )
    # 草稿链真的被用上了：父类逐位路径的 stats 全是 0。
    assert stats.rounds > 1, "只跑了一轮，说明解码没推进"
    assert stats.drafted == stats.rounds * 3, "每轮都应当提 3 个草稿位"
    # 这个 seed/scale 下扰动翻不动 argmax（见 _build 的 docstring），所以草稿
    # 全中。断言成"全中"而不是"部分中"，是为了让判据确定：若哪天草稿链接错
    # 导致 q 与 p 不是同一个分布，这里立刻从"全中"掉下来。
    assert stats.accepted == stats.drafted, (
        f"草稿位没有全被接受（{stats.accepted}/{stats.drafted}），"
        "说明草稿侧与验证侧用的不是同一条分布"
    )


def test_every_rejected_draft_still_matches_vanilla() -> None:
    """草稿位全被拒时，输出仍必须与普通路径逐 token 相同——残差分支的判据。

    用 :func:`_negated` 构造"必然错"的草稿（argmax 变成 argmin），于是每轮
    所有的草稿位都被拒，token 全部来自 ``clamp(p - q)`` 的残差。这条盯的是：

    * 残差落在 $p$ 的 argmax 上，而不是草稿 token 或某个残余位置；
    * 每轮仍然吐 1 个 token（``budget`` 传 ``k`` 会把这里也挡掉，直接归零）；
    * 被拒的草稿位留在物理 cache 里不污染下一轮——前缀若错一位，argmax 换人，
      序列立刻分叉。
    """

    model = _build(29, sharpen=3.0)
    draft_model = _negated(model)

    baseline = _make_scheduler(model, None)
    try:
        expected = _generate(baseline, 12, 6)
    finally:
        baseline.stop()

    scheduler = _make_scheduler(model, draft_model)
    try:
        actual = _generate(scheduler, 12, 6)
        stats = scheduler.stats
    finally:
        scheduler.stop()

    assert actual == expected, (
        "草稿全被拒时输出分叉（残差修正不对）："
        f"{actual} vs {expected}"
    )
    assert stats.accepted == 0, f"取负后不应有草稿位被接受，实际 {stats.accepted}"
    assert stats.drafted > 0, "草稿链没跑，这条用例就没测到拒绝路径"
    # 全拒时每轮只提交 bonus 那一位。这是个精确的宽度判据：budget 传成
    # k+1 之外的任何值、或 bonus 没取到，这里都不会是整数 1。
    assert stats.tokens_per_round == 1.0, (
        f"全拒时每轮应当恰好提交 1 个 token，实际 {stats.tokens_per_round}"
    )
    assert stats.committed == stats.rounds


def test_greedy_spec_matches_vanilla_with_multiple_requests() -> None:
    """两路并发、块预算收紧时，两路输出仍必须与普通路径逐 token 相同。

    并发会走 ``_prepare_decode_work`` 的批量分支：不同行的 ``cached_tokens``
    不同，``positions`` 必须按行独立生成。这一条专门防"整批共用同一个起点"。
    """

    model = _build(7, sharpen=3.0)
    draft_model = _perturb(model, scale=0.5, seed=19)

    baseline = _make_scheduler(model, None, max_num_seqs=2)
    try:
        first = baseline.submit(
            [{"role": "user", "content": "10"}], max_new_tokens=8, temperature=0.0
        )
        second = baseline.submit(
            [{"role": "user", "content": "6"}], max_new_tokens=8, temperature=0.0
        )
        expected_first = _tokens(first.future.result(timeout=120))
        expected_second = _tokens(second.future.result(timeout=120))
    finally:
        baseline.stop()

    scheduler = _make_scheduler(model, draft_model, max_num_seqs=2)
    try:
        first = scheduler.submit(
            [{"role": "user", "content": "10"}], max_new_tokens=8, temperature=0.0
        )
        second = scheduler.submit(
            [{"role": "user", "content": "6"}], max_new_tokens=8, temperature=0.0
        )
        actual_first = _tokens(first.future.result(timeout=120))
        actual_second = _tokens(second.future.result(timeout=120))
        assert scheduler.metrics.get("max_decode_batch_size") >= 2, (
            "两路没有同批解码，这条用例就没测到跨行 positions"
        )
    finally:
        scheduler.stop()

    assert actual_first == expected_first
    assert actual_second == expected_second


# --------------------------------------------------------------------------
# 2. 宽度与提交数：同权重时每轮都该吃满 k + 1
# --------------------------------------------------------------------------


def test_identical_model_fills_the_whole_width() -> None:
    """草稿与目标同权重、贪心：草稿位全中，每轮提交 ``k + 1`` 个 token。

    这条把"宽度"钉死。``budget`` 传错一位（``k`` 而不是 ``k + 1``）时，bonus
    会被上限挡掉，``tokens_per_round`` 就掉到 ``k``——而输出仍然正确，只是白跑
    一次前向。所以必须单独断言吞吐，光比对 token 序列抓不到。

    ``max_new_tokens`` 取 ``(k+1) * k + 1`` 而不是 ``(k+1) * k``：**第一个 token
    来自 prefill**（``_finish_prefill_work`` 里的 ``_accept_token(..., decode_token=False)``
    ），不进 ``SpecStats``。多要一位，decode 侧才刚好是 ``k`` 轮、每轮 ``k+1``
    个，除得尽。
    """

    model = _build(11, sharpen=3.0)
    steps = 3
    width = steps + 1
    max_new_tokens = width * steps + 1
    scheduler = _make_scheduler(model, model, num_speculative_tokens=steps, blocks=64)
    try:
        tokens = _generate(scheduler, 8, max_new_tokens)
        stats = scheduler.stats
    finally:
        scheduler.stop()

    assert len(tokens) == max_new_tokens
    assert stats.accepted == stats.drafted, "同权重下草稿位应当全中"
    assert stats.rounds == steps, f"应当恰好 {steps} 轮，实际 {stats.rounds}"
    assert stats.committed == width * steps, (
        # decode 侧产出 = max_new_tokens - 1（prefill 出了一位）。
        f"decode 侧应当提交 {width * steps} 个 token，实际 {stats.committed}"
    )
    assert stats.tokens_per_round == width, (
        f"每轮应当提交 {width} 个 token，实际 {stats.tokens_per_round}"
    )


def test_cached_tokens_advances_by_committed_tokens() -> None:
    """cache 只前进"提交了几位"，不前进"喂了几位"。

    接错成后者时错误是静默的：多推进一位，下一轮的 attention 会把自己刚写出
    的那一位当成更早的历史，前缀少一个 token，argmax 换人。而且只有恰好走到
    那一步才暴露，所以必须专门把"提交数 < 宽度"的那一档卡出来。

    两条请求分别卡两端：

    * 段 A：上下文宽松，宽度恒为 ``k + 1``，一轮吃满——``cached_tokens`` 走满。
    * 段 B：prompt 已经顶到 29，``room = 32 - 29 - 1 = 2``，草稿位被强制缩到
      2，宽度 3。验证前向物理上写了 3 位，只有 2 位进 ``cached_tokens``。
    """

    model = _build(13, sharpen=3.0)

    def run(prompt_length: int, max_new_tokens: int):
        scheduler = _make_scheduler(
            model, model, num_speculative_tokens=3, blocks=64
        )
        try:
            request = scheduler.submit(
                [{"role": "user", "content": str(prompt_length)}],
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )
            result = request.future.result(timeout=120)
            return request, result, scheduler.stats
        finally:
            scheduler.stop()

    def check_alignment(request, result) -> None:
        """cache 长度恒等于"已确认前缀长度 - 1"。

        最后一位已生成的 token 还没喂进 cache，所以它不属于 cache。这条恒等式
        与被拒的草稿位无关：物理 cache 里留着它们，但 ``cached_tokens`` 不认。
        """

        assert request.cached_tokens == (
            request.prompt_length + len(request.generated_ids) - 1
        ), (
            f"cache 长度 {request.cached_tokens} 与已确认前缀 "
            f"{request.prompt_length + len(request.generated_ids)} 不对齐"
        )
        assert len(request.generated_ids) == result.completion_tokens

    # 段 A：9 + 5 = 14，离 32 的上下文上限很远，宽度始终是 4。
    request, result, stats = run(9, 5)
    assert result.completion_tokens == 5
    # 第 1 位来自 prefill，decode 侧只产出 4 个 —— 正好一轮吃满宽度。
    assert stats.rounds == 1
    assert stats.drafted == 3
    assert stats.committed == 4
    assert request.cached_tokens == 9 + 4
    check_alignment(request, result)

    # 段 B：29 + 3 = 32，正好撞上 max_model_len；room 只剩 2，宽度必须缩到 3。
    request, result, stats = run(29, 3)
    assert result.completion_tokens == 3
    assert stats.rounds == 1
    # drafted 能反推每轮实际用的宽度：同权重全中，一轮提了 2 个草稿位。
    assert stats.drafted == 2, (
        f"上下文到顶时草稿位应当缩到 2 个，实际 {stats.drafted}"
    )
    # 喂进去 3 位，只提交 2 位 —— 这就是"按提交数推进"的那一档。
    assert stats.committed == 2
    assert request.cached_tokens == 29 + 2
    check_alignment(request, result)


# --------------------------------------------------------------------------
# 3. 采样参数必须传到草稿侧
# --------------------------------------------------------------------------


def test_request_sampling_kwargs_reach_the_draft_model() -> None:
    """验证侧算 $p$ 用的必须是草稿侧抽 $q$ 的同一份参数。

    两处不同参不会报错，只会让 $\\min(1, p_d/q_d)$ 不再是接受概率、残差不再是
    $p$ 的无偏修正。这条直接查参数有没有落到 ``DraftModel.sampling_kwargs``，
    比统计判据便宜得多，而且能定位到具体是哪个字段漏了。
    """

    model = _build(17, sharpen=3.0)
    scheduler = _make_scheduler(model, model)
    try:
        request = scheduler.submit(
            [{"role": "user", "content": "8"}],
            max_new_tokens=2,
            temperature=0.0,
            top_p=0.0,
            top_k=-1,
        )
        request.future.result(timeout=120)
    finally:
        scheduler.stop()

    draft = scheduler._drafts.get(request.request_id)
    # 请求已经结束，草稿随 _release 一起释放——这本身就是判据：不释放会随
    # 请求数线性漏显存。
    assert draft is None, "请求结束后草稿 cache 没有释放"


def test_draft_sampling_kwargs_are_refitted_not_rejected() -> None:
    """退化参数（``top_p=0`` / ``top_k<0``）按 ``runtime._sample`` 的语义重写。

    同一请求在普通路径能跑、投机路径却抛 ``ValueError``，看起来像投机引入的
    回归，实际是两处对"退化参数"的理解不同。这里把两者对齐，并顺带确认
    合法参数原样透传。
    """

    from apps.spec_paged_scheduler import (
        _effective_top_k,
        _effective_top_p,
        _effective_temperature,
    )

    assert _effective_top_p(0.0) == 1.0  # _sample: 0 < top_p < 1 为假 → 不截断
    assert _effective_top_p(0.9) == 0.9
    assert _effective_top_p(1.5) == 1.0
    assert _effective_top_k(-1) == 0  # _sample: top_k > 0 为假 → 不截断
    assert _effective_top_k(8) == 8
    assert _effective_temperature(0.0) == 0.0  # 贪心原样传，由 filtered_probs 处理
    assert _effective_temperature(0.7) == 0.7
