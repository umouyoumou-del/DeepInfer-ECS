"""形态 C 接进 :class:`~apps.paged_scheduler.PagedBatchScheduler`（含 300 TPS 生产级自适应三级门控）。

只覆写三个点，其余（准入、抢占、前缀复用、CPU offload、指标刷新）原样继承：

===============  ==========================================================
``_prepare_decode_work``  按三级门控（n-gram / DraftModel / 冷却回落）组 ``k + 1`` 验证 batch
``_finish_decode_work``   把 ``runtime._sample`` 换成 ``sample_chain_two_dist`` 并回填在线 α / T_base
``_release``              连草稿侧 cache 与请求级域/n-gram 状态一起释放
===============  ==========================================================

生产级增强（``adaptive_policy=True`` 开启，默认 ``False`` 以完全兼容既有确定性单测）：
1. **三级门控与自适应 k（``DraftPolicy``）**：按 ``(tier, domain, position_bucket)`` 在线估计 α，
   动态计算 ``k* = argmax τ(k)/(T_base(1+gk)+ck)``（带 8% 迟滞与 3 步低 α → 32 步冷却退避），
   混批时按最保守请求取 ``batch_k``。
2. **零成本 n-gram 旁路（``enable_ngram=True``）**：贪心请求或草稿冷却期先查上下文 ``NgramIndex``，
   命中时零显存零带宽直接产出草稿链（对应《300 TPS 融合方案》§4.5.4）。
3. **草稿异常优雅降级（``fallback_on_draft_error=True``）**：草稿前向发生 OOM 或瞬时异常时，
   释放该请求草稿缓存并自动退回普通 ``k=0`` 解码，不中断用户生成。
4. **生产级可观测性**：``SpecStats`` 与 Prometheus 指标暴露 ``effective_tps``、``avg_step_ms``、
   ``ngram_rounds``、``cooldown_skips``、``fallback_rounds`` 与 ``draft_errors``。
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
from deepinfer.engine.domain_classifier import classify_domain
from deepinfer.engine.draft_model import DraftModel, DraftProposal
from deepinfer.engine.draft_policy import (
    DOMAIN_CAP,
    DOMAIN_GENERAL,
    TIER_DRAFT_1B,
    TIER_FALLBACK,
    TIER_NGRAM,
    DraftPolicy,
    NgramIndex,
    batch_k,
    bucket_position,
)
from deepinfer.engine.kv_cache import CacheOutOfMemoryError
from deepinfer.engine.spec_sample import TorchRng, filtered_probs, sample_chain_two_dist

__all__ = ["SpecPagedScheduler", "SpecStats"]


@dataclass
class SpecStats:
    """投机解码生产级统计账本：吞吐、接受率、n-gram 命中、冷却与降级一目了然。"""

    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    committed: int = 0
    ngram_rounds: int = 0
    ngram_accepted: int = 0
    fallback_rounds: int = 0
    cooldown_skips: int = 0
    draft_errors: int = 0
    total_step_ms: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        """``accepted / drafted``。0 表示草稿全废，1 表示 q 与 p 完全一致。"""
        return 0.0 if self.drafted == 0 else self.accepted / self.drafted

    @property
    def tokens_per_round(self) -> float:
        """每轮前向吐出几个 token。纯解码是 1.0，理论上限是 ``k + 1``。"""
        return 0.0 if self.rounds == 0 else self.committed / self.rounds

    @property
    def avg_step_ms(self) -> float:
        """平均每轮验证耗时（毫秒）。"""
        return 0.0 if self.rounds == 0 else self.total_step_ms / self.rounds

    @property
    def effective_tps(self) -> float:
        """按已提交 token 与累计步耗时折算的实测吞吐（tokens/s）。"""
        if self.total_step_ms <= 0.0:
            return 0.0
        return (self.committed / self.total_step_ms) * 1000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds,
            "drafted": self.drafted,
            "accepted": self.accepted,
            "committed": self.committed,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "tokens_per_round": round(self.tokens_per_round, 4),
            "avg_step_ms": round(self.avg_step_ms, 3),
            "effective_tps": round(self.effective_tps, 2),
            "ngram_rounds": self.ngram_rounds,
            "ngram_accepted": self.ngram_accepted,
            "fallback_rounds": self.fallback_rounds,
            "cooldown_skips": self.cooldown_skips,
            "draft_errors": self.draft_errors,
        }


@dataclass
class _SpecDecodeWork(_DecodeWork):
    """在普通 decode work 上挂草稿链、验证宽度与门控元信息。"""

    proposals: list[DraftProposal] = field(default_factory=list)
    width: int = 1
    tiers: list[int] = field(default_factory=list)
    domains: list[int] = field(default_factory=list)
    pos_buckets: list[int] = field(default_factory=list)


class SpecPagedScheduler(PagedBatchScheduler):
    """带真草稿模型与 300 TPS 三级门控的 paged 调度器。

    ``draft_model=None`` 时逐位退化成父类行为（用于 A/B 对照）；
    ``adaptive_policy=True`` 开启生产级 ``DraftPolicy`` 自适应 k、冷却退避与 n-gram 旁路。
    """

    def __init__(
        self,
        runtime: Any,
        draft_model: Any | None = None,
        *,
        num_speculative_tokens: int = 4,
        draft_seed: int | None = None,
        verify_seed: int | None = None,
        adaptive_policy: bool = False,
        enable_ngram: bool = True,
        ngram_order: int = 3,
        fallback_on_draft_error: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(runtime, **kwargs)
        if num_speculative_tokens < 1:
            raise ValueError(
                f"num_speculative_tokens 至少为 1，收到 {num_speculative_tokens}"
            )
        self.draft_model = draft_model
        self.num_speculative_tokens = int(num_speculative_tokens)
        self.adaptive_policy = bool(adaptive_policy)
        self.enable_ngram = bool(enable_ngram)
        self.fallback_on_draft_error = bool(fallback_on_draft_error)
        self.policy = DraftPolicy()
        self.stats = SpecStats()
        self._verify_rng = TorchRng(runtime.device, seed=verify_seed)
        self._draft_seed = draft_seed
        self._drafts: dict[int, DraftModel] = {}
        self._domains: dict[int, int] = {}
        self._ngrams: dict[int, NgramIndex] = {}
        self._ngram_order = max(2, int(ngram_order))
        self._ngram_fed_len: dict[int, int] = {}

    # -- 只读属性 ---------------------------------------------------------

    @property
    def spec_enabled(self) -> bool:
        return (self.draft_model is not None or (self.adaptive_policy and self.enable_ngram)) and self.num_speculative_tokens >= 1

    # -- 草稿模型与门控状态的生命周期 -------------------------------------

    def _draft_for(self, request: PagedScheduledRequest) -> DraftModel:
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

    def _domain_for(self, request: PagedScheduledRequest) -> int:
        dom = self._domains.get(request.request_id)
        if dom is not None:
            return dom
        prompt_text = getattr(request, "prompt", None) or getattr(request, "prompt_text", None)
        if not prompt_text and hasattr(self.runtime, "tokenizer") and request.prompt_ids:
            try:
                prompt_text = self.runtime.tokenizer.decode(request.prompt_ids[-256:], skip_special_tokens=True)
            except Exception:  # noqa: BLE001
                prompt_text = None
        dom = classify_domain(prompt_text)
        self._domains[request.request_id] = dom
        return dom

    def _ngram_for(self, request: PagedScheduledRequest, prefix: Sequence[int]) -> NgramIndex:
        idx = self._ngrams.get(request.request_id)
        if idx is None:
            idx = NgramIndex(self._ngram_order)
            self._ngrams[request.request_id] = idx
            self._ngram_fed_len[request.request_id] = 0
        fed = self._ngram_fed_len.get(request.request_id, 0)
        if len(prefix) > fed:
            idx.feed(list(prefix[max(0, fed - self._ngram_order):]))
            self._ngram_fed_len[request.request_id] = len(prefix)
        return idx

    def _one_hot_proposal(self, tokens: list[int], vocab_size: int) -> DraftProposal:
        probs: list[torch.Tensor] = []
        for tok in tokens:
            q = torch.zeros(vocab_size, dtype=torch.float32, device=self.runtime.device)
            if 0 <= tok < vocab_size:
                q[tok] = 1.0
            probs.append(q)
        return DraftProposal(tokens=tokens, probs=probs)

    def _release(self, request: PagedScheduledRequest) -> None:
        self._drafts.pop(request.request_id, None)
        self._domains.pop(request.request_id, None)
        self._ngrams.pop(request.request_id, None)
        self._ngram_fed_len.pop(request.request_id, None)
        super()._release(request)

    # -- 接入点 1/3：块预算 -----------------------------------------------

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

    # -- 接入点 2/3：自适应三级草稿 + 组验证 batch -------------------------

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

        room = min(
            self.max_model_len - request.cached_tokens for request in active
        ) - 1

        req_domains: list[int] = []
        req_buckets: list[int] = []
        req_tiers: list[int] = []

        if self.adaptive_policy:
            self.policy.tick += 1
            ks: list[int] = []
            for request in active:
                dom = self._domain_for(request)
                pb = bucket_position(len(request.generated_ids))
                req_domains.append(dom)
                req_buckets.append(pb)
                if self.draft_model is None:
                    tier = TIER_NGRAM if self.enable_ngram else TIER_FALLBACK
                elif self.policy.in_cooldown(TIER_DRAFT_1B, dom, pb):
                    self.stats.cooldown_skips += 1
                    self.metrics.inc("spec_cooldown_skips_total")
                    tier = TIER_NGRAM if (self.enable_ngram and request.temperature <= 0.0) else TIER_FALLBACK
                else:
                    tier = TIER_DRAFT_1B
                req_tiers.append(tier)
                if tier == TIER_FALLBACK:
                    ks.append(0)
                elif tier == TIER_NGRAM:
                    ks.append(min(self.num_speculative_tokens, DOMAIN_CAP.get(dom, 4)))
                else:
                    k_opt = self.policy.k_for(tier, dom, pb)
                    ks.append(min(self.num_speculative_tokens, max(0, k_opt)))
            planned_k = batch_k(ks)
            steps = min(planned_k, max(0, room))
        else:
            steps = min(self.num_speculative_tokens, max(0, room))
            req_domains = [DOMAIN_GENERAL] * len(active)
            req_buckets = [0] * len(active)
            req_tiers = [TIER_DRAFT_1B] * len(active)

        if steps < 1:
            if self.adaptive_policy:
                self.stats.fallback_rounds += 1
                self.metrics.inc("spec_fallback_rounds_total")
            return super()._prepare_decode_work()

        width = steps + 1
        ready: list[PagedScheduledRequest] = []
        ready_tiers: list[int] = []
        ready_domains: list[int] = []
        ready_buckets: list[int] = []
        for request, tier, dom, pb in zip(active, req_tiers, req_domains, req_buckets):
            if request.cancelled:
                self._fail(request, GenerationCancelledError("request cancelled"))
                continue
            try:
                self._ensure_decode_blocks(request, width=width)
            except CacheOutOfMemoryError as exc:
                self._fail(request, exc)
                continue
            ready.append(request)
            ready_tiers.append(tier)
            ready_domains.append(dom)
            ready_buckets.append(pb)
        if not ready:
            return None, True

        proposals: list[DraftProposal] = []
        used_tiers: list[int] = []
        vocab_size = getattr(getattr(self.runtime, "model", None), "vocab_size", 0) or getattr(
            getattr(getattr(self.runtime, "model", None), "config", None), "vocab_size", 0
        )

        for request, tier in zip(ready, ready_tiers):
            prefix = list(request.prompt_ids) + list(request.generated_ids)
            # 零成本 n-gram 快速通道（仅在贪心采样且开启 adaptive_policy + enable_ngram 时尝试）
            ngram_prop: DraftProposal | None = None
            if (
                self.adaptive_policy
                and self.enable_ngram
                and request.temperature <= 0.0
                and vocab_size > 0
            ):
                ng = self._ngram_for(request, prefix)
                cand = ng.propose(prefix, steps)
                if len(cand) == steps:
                    ngram_prop = self._one_hot_proposal(cand, vocab_size)

            if ngram_prop is not None:
                proposals.append(ngram_prop)
                used_tiers.append(TIER_NGRAM)
                continue

            if self.draft_model is None or tier == TIER_NGRAM:
                # 无草稿模型且 n-gram 未凑够 steps 位 → 退回普通解码
                self.stats.fallback_rounds += 1
                self.metrics.inc("spec_fallback_rounds_total")
                return super()._prepare_decode_work()

            try:
                proposals.append(self._draft_for(request).propose(prefix, budget=steps))
                used_tiers.append(TIER_DRAFT_1B)
            except BaseException as exc:  # noqa: BLE001
                self._maybe_clear_cuda_oom(exc)
                self.stats.draft_errors += 1
                self.metrics.inc("spec_draft_errors_total")
                if self.fallback_on_draft_error:
                    self._drafts.pop(request.request_id, None)
                    self.stats.fallback_rounds += 1
                    self.metrics.inc("spec_fallback_rounds_total")
                    return super()._prepare_decode_work()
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
            tiers=used_tiers,
            domains=ready_domains,
            pos_buckets=ready_buckets,
        )
        if self.runtime.device.type == "cuda" and self.enable_prefill_decode_overlap:
            work.started_event = torch.cuda.Event(enable_timing=True)
            work.finished_event = torch.cuda.Event(enable_timing=True)
        return work, True

    # -- 接入点 3/3：验证 + 多 token 提交 + 在线 α / T_base 回填 -----------

    def _finish_decode_work(self, work: _DecodeWork, logits: torch.Tensor) -> bool:
        if not isinstance(work, _SpecDecodeWork):
            return super()._finish_decode_work(work, logits)

        elapsed_s = self._work_elapsed(work)
        step_ms = max(0.0, float(elapsed_s) * 1000.0)
        self.metrics.observe("decode_step_seconds", elapsed_s)
        self.metrics.inc("decode_steps_total")
        previous_batch = int(self.metrics.get("max_decode_batch_size", 0))
        self.metrics.set_gauge(
            "max_decode_batch_size", max(previous_batch, len(work.requests))
        )
        self.metrics.set_gauge("spec_verify_width", work.width)
        self.metrics.set_gauge("spec_effective_k", max(0, work.width - 1))

        committed_total = 0
        for row, request in enumerate(work.requests):
            if request.finished:
                continue
            if request.cancelled:
                self._fail(request, GenerationCancelledError("request cancelled"))
                continue
            proposal = work.proposals[row]
            tier = work.tiers[row] if row < len(work.tiers) else TIER_DRAFT_1B
            dom = work.domains[row] if row < len(work.domains) else DOMAIN_GENERAL
            pb = work.pos_buckets[row] if row < len(work.pos_buckets) else 0

            draft_obj = self._drafts.get(request.request_id)
            if draft_obj is not None:
                sampling_kwargs = draft_obj.sampling_kwargs
            else:
                sampling_kwargs = {
                    "temperature": _effective_temperature(request.temperature),
                    "top_p": _effective_top_p(request.top_p),
                    "top_k": _effective_top_k(request.top_k),
                }

            try:
                target_probs = [
                    filtered_probs(
                        logits[row, index],
                        **sampling_kwargs,  # type: ignore[arg-type]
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
            self.stats.total_step_ms += step_ms
            if tier == TIER_NGRAM:
                self.stats.ngram_rounds += 1
                self.stats.ngram_accepted += accepted
                self.metrics.inc("spec_ngram_rounds_total")

            if self.adaptive_policy and len(proposal.tokens) > 0:
                self.policy.record(
                    tier,
                    dom,
                    pb,
                    accepted,
                    len(proposal.tokens),
                    step_ms,
                )

            self.metrics.inc("spec_rounds_total")
            self.metrics.inc("spec_draft_tokens_total", len(proposal.tokens))
            self.metrics.inc("spec_accepted_tokens_total", accepted)

        self.metrics.inc("decode_tokens_total", committed_total)
        self.metrics.set_gauge("spec_acceptance_rate", self.stats.acceptance_rate)
        self.metrics.set_gauge("spec_tokens_per_round", self.stats.tokens_per_round)
        self.metrics.set_gauge("spec_effective_tps", self.stats.effective_tps)
        return True


def _effective_temperature(temperature: float) -> float:
    return float(temperature)


def _effective_top_p(top_p: float) -> float:
    value = float(top_p)
    return 1.0 if value <= 0.0 else min(value, 1.0)


def _effective_top_k(top_k: int) -> int:
    return max(0, int(top_k))
