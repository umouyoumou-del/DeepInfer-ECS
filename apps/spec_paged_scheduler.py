"""形态 C 接进 :class:`~apps.paged_scheduler.PagedBatchScheduler`。

只覆写三个点，其余（准入、抢占、前缀复用、CPU offload、指标刷新）原样继承：

===============  ==========================================================
``_prepare_decode_work``  先把草稿跑出来，再按 ``k + 1`` 的宽度组验证 batch
``_finish_decode_work``   把 ``runtime._sample`` 换成 ``sample_chain_two_dist``
``_release``              连草稿侧 cache 一起释放
===============  ==========================================================

``_launch_decode_work`` **不用覆写**：它只负责把 ``work.input_ids`` /
``work.positions`` / ``work.views`` 送进前向。把宽度从 1 改成 ``k + 1`` 之后，
同一段代码就是对 ``k + 1`` 个位置的验证前向。

一、为什么宽度是 ``k + 1`` 而不是 ``k``
--------------------------------------
目标侧 cache 覆盖 ``prompt + generated[:-1]``，也就是"最后一个已生成 token 还没
喂进去"。所以一次验证要喂::

    [generated[-1], d_0, d_1, ..., d_{k-1}]        # 共 k + 1 位

对应 ``k + 1`` 行 logits::

    row 0  ←  generated[-1]  →  p_0，验证 d_0
    row 1  ←  d_0            →  p_1，验证 d_1
    ...
    row k  ←  d_{k-1}        →  p_k，全接受时的 bonus 分布

最后一行是白拿的那位：它本来就要算，不拿来当 bonus 等于每轮少吐一个 token。
这也解释了 ``sample_chain_two_dist`` 的 ``budget`` 为什么必须传 ``k + 1``——
它是**含 bonus 的返回长度上限**，传 ``k`` 会把 bonus 挡掉。

二、cache 只前进"提交了几个 token"，不前进"喂了几个 token"
----------------------------------------------------------
验证前向物理上写了 ``k + 1`` 个位置，但只有 ``accepted + 1`` 个被提交（残差/bonus
那一位还没喂）。所以::

    request.cached_tokens += len(committed_chain)

被拒的草稿位留在物理 cache 里没关系：下一轮从新的 ``cached_tokens`` 起按位置
覆写，attention 的 ``seq_lens`` 只认 ``cached_tokens``。**不要**在这里做压缩，
那是前缀缓存的事，不是投机解码的事。

三、草稿侧 cache 永远是"已确认前缀"的函数
------------------------------------------
草稿模型的前缀恒为 ``prompt_ids + generated_ids``（全部已提交 token），
:meth:`DraftModel._align` 负责把它对齐——截掉多余草稿位、补算缺的几位。
好处是抢占/回滚不需要任何额外处理：序列本身没变，cache 自动收敛；坏处是每个
请求一份 dense draft cache，长度随上下文线性增长（见文末"已知取舍"）。

四、贪心不需要单独分支
----------------------
``temperature <= 0`` 时 ``filtered_probs`` 返回 one-hot，双分布路径退化成
"``p[d]`` 是 1 就接受、是 0 就拒绝，残差唯一落在 argmax"。这与
``accepted_and_bonus`` 的行为逐位相同，所以这里不写分支——少一条路径，就少
一条没被测到的路径。

已知取舍
--------
1. **草稿前向是 per-request 串行的**，没有跨请求 batch。``k`` 步自回归本来
   就是串行，但把 N 个请求的草稿前向 batch 起来仍能省 N-1 次 kernel launch。
   窄验证阶段先不做：正确性判据不依赖它，做了反而让"每轮省了多少"难以归因。
2. **draft cache 是 dense 的**（``torch.cat`` 增长）。8 路 32k 上下文 × 3B 草稿
   模型会吃掉可观的显存。上生产前应换成 paged draft cache，与目标侧共享
   同一套块管理。
3. **草稿模型首次 propose 要重算整段 prompt**。同样是因为没有 paged draft
   cache；单请求窄验证下这只发生在第一轮。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from apps.paged_scheduler import (
    GenerationCancelledError,
    PagedBatchScheduler,
    PagedScheduledRequest,
    RequestState,
    _DecodeWork,
)
from deepinfer.engine.draft_model import DraftModel, DraftProposal
from deepinfer.engine.kv_cache import CacheOutOfMemoryError
from deepinfer.engine.spec_sample import TorchRng, filtered_probs, sample_chain_two_dist

__all__ = ["SpecPagedScheduler", "SpecStats"]


@dataclass
class SpecStats:
    """一轮投机解码的账。累积成接受率，是形态 C 唯一值得先看的数字。"""

    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    committed: int = 0

    @property
    def acceptance_rate(self) -> float:
        """``accepted / drafted``。0 表示草稿全废，1 表示 q 与 p 完全一致。"""

        return 0.0 if self.drafted == 0 else self.accepted / self.drafted

    @property
    def tokens_per_round(self) -> float:
        """每轮前向吐出几个 token。纯解码是 1.0，理论上限是 ``k + 1``。"""

        return 0.0 if self.rounds == 0 else self.committed / self.rounds


@dataclass
class _SpecDecodeWork(_DecodeWork):
    """在普通 decode work 上挂两样东西：草稿链、验证宽度。

    ``proposals[i]`` 与 ``requests[i]`` 一一对应；``tokens`` 的长度就是
    ``width - 1``。把 ``q`` 挂在 work 上而不是重算，是为了守住
    ``DraftModel`` 的那条不变量：喂给验证的 ``q`` 必须**就是**抽草稿时用的那条。
    """

    proposals: list[DraftProposal] = field(default_factory=list)
    width: int = 1


class SpecPagedScheduler(PagedBatchScheduler):
    """带真草稿模型的 paged 调度器。

    ``draft_model=None`` 时逐位退化成父类行为（用于 A/B 对照：同一份代码、
    同一套请求，只差一个开关）。这在做"投机到底快了多少"的测量时很重要——
    两条路径共用准入、分块、抢占逻辑，差异才归因得到投机本身。
    """

    def __init__(
        self,
        runtime: Any,
        draft_model: Any | None = None,
        *,
        num_speculative_tokens: int = 4,
        draft_seed: int | None = None,
        verify_seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(runtime, **kwargs)
        if num_speculative_tokens < 1:
            raise ValueError(
                f"num_speculative_tokens 至少为 1，收到 {num_speculative_tokens}"
            )
        self.draft_model = draft_model
        self.num_speculative_tokens = int(num_speculative_tokens)
        self.stats = SpecStats()
        # 草稿侧的随机源每个请求一份（见 _draft_for），验证侧共享一份。
        # 反过来会让"同一请求的草稿在不同轮次互相污染"，虽然无偏性不受影响，
        # 但复现单个请求的行为会变得很难。
        self._verify_rng = TorchRng(runtime.device, seed=verify_seed)
        self._draft_seed = draft_seed
        self._drafts: dict[int, DraftModel] = {}

    # -- 只读属性 ---------------------------------------------------------

    @property
    def spec_enabled(self) -> bool:
        return self.draft_model is not None and self.num_speculative_tokens >= 1

    # -- 草稿模型的生命周期 -----------------------------------------------

    def _draft_for(self, request: PagedScheduledRequest) -> DraftModel:
        """取（或建）该请求专属的草稿提议器。

        采样参数取自请求本身，构造后由 ``DraftModel.sampling_kwargs`` 统一对外
        提供——验证侧算 $p$ 必须用这同一份参数，这是双分布接受概率成立的前提。
        """

        draft = self._drafts.get(request.request_id)
        if draft is not None:
            return draft
        seed = None if self._draft_seed is None else self._draft_seed + request.request_id
        draft = DraftModel(
            self.draft_model,
            num_speculative_tokens=self.num_speculative_tokens,
            temperature=_effective_temperature(request.temperature),
            top_p=_effective_top_p(request.top_p),
            top_k=_effective_top_k(request.top_k),
            seed=seed,
        )
        self._drafts[request.request_id] = draft
        return draft

    def _release(self, request: PagedScheduledRequest) -> None:
        self._drafts.pop(request.request_id, None)
        super()._release(request)

    # -- 接入点 1/3：块预算（父类按 1 位算，这里按 width 位算） -----------

    def _ensure_decode_blocks(
        self, request: PagedScheduledRequest, *, width: int = 1
    ) -> None:
        required = (
            request.cached_tokens + width + self.block_size - 1
        ) // self.block_size
        missing = required - len(request.block_ids)
        if missing <= 0:
            return
        request.block_ids.extend(self.manager.allocator.allocate(missing))

    # -- 接入点 2/3：草稿 + 组验证 batch ----------------------------------

    def _prepare_decode_work(self) -> tuple[_DecodeWork | None, bool]:
        if not self.spec_enabled:
            return super()._prepare_decode_work()

        active = [
            request
            for request in list(self.running)
            if not request.finished and request.state == RequestState.DECODE
        ]
        if not active:
            return None, False

        # 上下文快到顶时草稿位放不下：宽度先缩到放得下，缩成 1 位就退回父类。
        # 用 active（而不是剔除失败项之后的 ready）算，是为了避免"先分配块、
        # 再发现宽度要变"的循环依赖。少算几路只会让 k 偏小，不会越界。
        room = min(
            self.max_model_len - request.cached_tokens for request in active
        ) - 1
        steps = min(self.num_speculative_tokens, max(0, room))
        if steps < 1:
            return super()._prepare_decode_work()
        width = steps + 1

        ready: list[PagedScheduledRequest] = []
        for request in active:
            if request.cancelled:
                self._fail(request, GenerationCancelledError("request cancelled"))
                continue
            try:
                self._ensure_decode_blocks(request, width=width)
            except CacheOutOfMemoryError as exc:
                self._fail(request, exc)
                continue
            ready.append(request)
        if not ready:
            return None, True

        proposals: list[DraftProposal] = []
        for request in ready:
            # 前缀 = 全部已提交 token。d_0 由此预测的正是"generated[-1] 之后"
            # 那一位，与验证 batch 的 row 0 严格对位。
            prefix = list(request.prompt_ids) + list(request.generated_ids)
            try:
                proposals.append(self._draft_for(request).propose(prefix, budget=steps))
            except BaseException as exc:  # noqa: BLE001
                self._maybe_clear_cuda_oom(exc)
                # 草稿挂了不影响已确认前缀：这一路出局，其余下一轮重来。
                self._fail(request, exc)
                return None, True

        try:
            input_ids = torch.tensor(
                [
                    [request.generated_ids[-1], *proposal.tokens]
                    for request, proposal in zip(ready, proposals)
                ],
                dtype=torch.long,
                device=self.runtime.device,
            )
            positions = torch.tensor(
                [
                    [request.cached_tokens + offset for offset in range(width)]
                    for request in ready
                ],
                dtype=torch.long,
                device=self.runtime.device,
            )
            max_length = max(request.cached_tokens for request in ready) + width
            views = self.manager.make_views(
                [request.block_ids for request in ready],
                [request.cached_tokens for request in ready],
                max_length=max_length,
                new_tokens=width,
            )
        except BaseException as exc:  # noqa: BLE001
            self._maybe_clear_cuda_oom(exc)
            for request in ready:
                self._fail(request, exc)
            return None, True

        work = _SpecDecodeWork(
            requests=ready,
            input_ids=input_ids,
            positions=positions,
            views=views,
            proposals=proposals,
            width=width,
        )
        if self.runtime.device.type == "cuda" and self.enable_prefill_decode_overlap:
            work.started_event = torch.cuda.Event(enable_timing=True)
            work.finished_event = torch.cuda.Event(enable_timing=True)
        return work, True

    # -- 接入点 3/3：验证 + 多 token 提交 ---------------------------------

    def _finish_decode_work(self, work: _DecodeWork, logits: torch.Tensor) -> bool:
        if not isinstance(work, _SpecDecodeWork):
            return super()._finish_decode_work(work, logits)

        self.metrics.observe("decode_step_seconds", self._work_elapsed(work))
        self.metrics.inc("decode_steps_total")
        previous_batch = int(self.metrics.get("max_decode_batch_size", 0))
        self.metrics.set_gauge(
            "max_decode_batch_size", max(previous_batch, len(work.requests))
        )
        self.metrics.set_gauge("spec_verify_width", work.width)

        committed_total = 0
        for row, request in enumerate(work.requests):
            if request.finished:
                continue
            if request.cancelled:
                self._fail(request, GenerationCancelledError("request cancelled"))
                continue
            proposal = work.proposals[row]
            try:
                target_probs = [
                    filtered_probs(
                        logits[row, index],
                        **self._drafts[request.request_id].sampling_kwargs,  # type: ignore[arg-type]
                    )
                    for index in range(work.width)
                ]
                tokens, accepted = sample_chain_two_dist(
                    proposal.tokens,
                    proposal.probs,
                    target_probs,
                    budget=work.width,
                    rng=self._verify_rng,
                )
            except BaseException as exc:  # noqa: BLE001
                self._fail(request, exc)
                continue

            # 提交链本身。`_accept_token` 可能在链中间触发 EOS / 停止串 / 长度
            # 上限并就地 finish，所以必须逐位检查——一口气 extend 会越过终止点。
            committed = 0
            for token in tokens:
                self._accept_token(request, token, decode_token=True)
                committed += 1
                if request.finished:
                    break
            request.cached_tokens += committed
            committed_total += committed

            self.stats.rounds += 1
            self.stats.drafted += len(proposal.tokens)
            self.stats.accepted += accepted
            self.stats.committed += committed
            self.metrics.inc("spec_rounds_total")
            self.metrics.inc("spec_draft_tokens_total", len(proposal.tokens))
            self.metrics.inc("spec_accepted_tokens_total", accepted)

        # 与父类保持同一口径：批级记一次"这一轮 decode 产出多少 token"。
        # （`_accept_token` 里还有一次逐 token 的计数，父类同样如此，不改动它
        # 以免动到既有看板的量纲——两条路径虚高同样的倍数，比值仍然可比。）
        self.metrics.inc("decode_tokens_total", committed_total)
        self.metrics.set_gauge("spec_acceptance_rate", self.stats.acceptance_rate)
        self.metrics.set_gauge("spec_tokens_per_round", self.stats.tokens_per_round)
        return True


# --------------------------------------------------------------------------
# 采样参数的"行为等价重写"
#
# 这三个函数**不改变语义**，只是把 `runtime._sample` 实际做的映射写成显式的。
# 写出来是因为 `DraftModel` 会对越界参数报错，而 `_sample` 会静默忽略：
# 同一个请求在不带投机时能跑、带上就 ValueError，看起来像投机引入的回归，
# 其实是两处对退化参数的理解不同。这里把它们对齐成"和 _sample 一样"。
# --------------------------------------------------------------------------


def _effective_temperature(temperature: float) -> float:
    """``temperature <= 0`` 在 `_sample` 里就是贪心；原样传给 ``filtered_probs``。"""

    return float(temperature)


def _effective_top_p(top_p: float) -> float:
    """``top_p <= 0`` 在 `_sample` 里等价于不截断（``0 < top_p < 1`` 为假）。"""

    value = float(top_p)
    return 1.0 if value <= 0.0 else min(value, 1.0)


def _effective_top_k(top_k: int) -> int:
    """``top_k <= 0`` 在 `_sample` 里等价于不截断（``top_k > 0`` 为假）。"""

    return max(0, int(top_k))
