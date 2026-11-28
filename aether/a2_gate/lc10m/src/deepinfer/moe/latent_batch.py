"""Many locates, one pass over the cache: what makes questions over a disk-resident 10M cache affordable.

:func:`~deepinfer.moe.latent_reread.locate` runs one query through all 27 layers, and each
layer reads every cached slot.  With the cache on a disk that reads 34-80 MB/s, that is
165 GiB - 37 to 87 minutes - per query.  :func:`locate_many` runs a whole set of queries
layer by layer instead: the layer is staged once (:class:`~deepinfer.moe.latent_stream.LayerStage`)
and every query takes its step through it.  Per query the arithmetic is exactly
``locate``'s fused path - the same calls in the same order on the same bytes (the staged
layer *is* a one-layer ``LatentKVCache``) - so the masses are bit-identical; only the
order across queries changes.

:class:`BatchedScorer` turns that into whole question-answering runs: each question runs in
its own thread, unmodified, and its ``score_blocks`` calls are collected; when every live
question is waiting for a locate, one pass answers them all.  Every result is memoized on
disk, so a run that is stopped replays its questions up to where it was without touching
the cache again.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from deepinfer.moe import deepseek_longctx, latent_locate, latent_reread
from deepinfer.moe.latent_mla import LatentKVCache, extent_regions
from deepinfer.moe.latent_stream import LayerPrefetcher, LayerStage

BLOCK = latent_reread.BLOCK


@dataclass
class LocateRequest:
    query_ids: list[int]
    reduce: str = "sum"
    score_tokens: list[int] | None = None
    # filled in by locate_many
    mass: torch.Tensor | None = None
    seconds: float = 0.0

    def key(self, salt: str) -> str:
        payload = json.dumps(
            [salt, [int(t) for t in self.query_ids], self.reduce,
             None if self.score_tokens is None else [int(t) for t in self.score_tokens]],
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:32]


@dataclass
class _Running:
    request: LocateRequest
    hidden: torch.Tensor
    block_start: int
    block_length: int
    regions: list
    keep: list[int] | None
    total: torch.Tensor
    seconds: float = 0.0


@torch.inference_mode()
def locate_many(
    session,
    requests: Sequence[LocateRequest],
    *,
    stage_layer: Callable[[int], object],
    point: Callable[[], None] | None = None,
    progress: Callable[[int, float, float], None] | None = None,
    resume_dir: str | None = None,
    salt: str = "",
    locate_options: dict | None = None,
) -> list[torch.Tensor]:
    """Block masses of every request over the session's whole cache, one staged layer at a time.

    ``stage_layer(layer)`` returns a one-layer cache (``LayerStage``) holding that layer's
    slots ``[0, session.length)``; it is called once per layer.  ``point`` (a
    :class:`~deepinfer.moe.latent_stream.GpuYield` point) runs between queries.  Returns, for
    each request, what ``latent_reread.locate(session, ids, reduce=..., score_tokens=...)``
    returns: the summed per-block mass, ``[ceil(length / 64)]`` fp32 on the GPU.

    ``resume_dir``: after every layer the running state of every query (its hidden states and
    the masses so far, a few MB) is written there under a key of the batch; a call with the
    same batch continues after the last finished layer.  A pass over a 10M cache can take
    hours, and the bytes it continues from are exactly the ones it would have computed.

    ``locate_options`` go to ``locate_attention`` (launch settings).  On the A2, 4 warps
    instead of the default 8 is 1.4-1.5x faster and gives the same bits
    (``scripts/a2_locate_tune.py``).
    """

    length = session.length
    blocks = -(-length // BLOCK)
    query_start = session.next_position
    store = session.rt.expert_store
    running: list[_Running] = []
    for request in requests:
        ids = torch.as_tensor(request.query_ids, dtype=torch.long).view(-1)
        parts = session._blocks(query_start, ids.numel())
        if len(parts) != 1:
            raise ValueError("a batched locate query must fit one prefill block")
        block_start, block_length = parts[0]
        regions = extent_regions([list(e) for e in session.extents], block_start, session.positions)
        if not latent_locate.aligned(regions, length):
            raise ValueError("batched locate needs block-aligned regions (the fused path)")
        keep = None
        if request.score_tokens is not None:
            keep = [token for token in request.score_tokens if 0 <= token < block_length]
        running.append(_Running(
            request=request, hidden=session._embed(ids).to(session.device), block_start=block_start,
            block_length=block_length, regions=regions, keep=keep,
            total=torch.zeros(blocks, dtype=torch.float32, device=session.device),
        ))
    began = time.perf_counter()
    first_layer = 0
    state_path = None
    if resume_dir is not None:
        os.makedirs(resume_dir, exist_ok=True)
        batch_key = hashlib.sha256("|".join(r.key(salt) for r in requests).encode()).hexdigest()[:24]
        state_path = os.path.join(resume_dir, f"pass_{batch_key}.pt")
        if os.path.exists(state_path):
            saved = torch.load(state_path, map_location=session.device)
            first_layer = int(saved["next_layer"])
            for item, hidden, total, seconds in zip(running, saved["hidden"], saved["total"], saved["seconds"]):
                item.hidden, item.total, item.seconds = hidden, total, float(seconds)
    for index, layer in enumerate(session.layers):
        if index < first_layer:
            continue
        staged_at = time.perf_counter()
        stage = stage_layer(index)
        staged = time.perf_counter() - staged_at
        for item in running:
            if point is not None:
                point()
            t = time.perf_counter()
            hidden = item.hidden
            n = item.block_length
            x = layer.input_layernorm(hidden)
            q_nope, q_pe, latent, pe = session._project(layer, x, item.block_start)
            attended, mass = latent_locate.locate_attention(
                session.weights[index], stage, 0, q_nope, q_pe, latent, pe,
                item.block_start, item.regions, positions=session.positions, rope=session.rope,
                length=length, blocks=blocks, reduce=item.request.reduce, keep_tokens=item.keep,
                **(locate_options or {}),
            )
            item.total += mass
            hidden = hidden + layer.self_attn.o_proj(attended.reshape(n, session.num_heads * session.v_dim))
            del q_nope, q_pe, latent, pe, attended, x, mass
            torch.cuda.synchronize()
            x = layer.post_attention_layernorm(hidden)
            if index in session.moe_layers and n > session.small_moe_tokens:
                hidden = hidden + deepseek_longctx.moe_prefill(store, layer.mlp, x, index)
            elif index in session.moe_layers:
                hidden = hidden + layer.mlp(x.unsqueeze(0))[0]
            else:
                hidden = hidden + layer.mlp(x)
            del x
            torch.cuda.synchronize()
            item.hidden = hidden
            item.seconds += time.perf_counter() - t
        if state_path is not None and index + 1 < len(session.layers):
            temporary = state_path + ".tmp"
            torch.save({
                "next_layer": index + 1,
                "hidden": [item.hidden for item in running],
                "total": [item.total for item in running],
                "seconds": [item.seconds for item in running],
            }, temporary)
            os.replace(temporary, state_path)
        if progress is not None:
            progress(index, staged, time.perf_counter() - began)
    if state_path is not None and os.path.exists(state_path):
        os.remove(state_path)
    out = []
    for item in running:
        item.request.mass = item.total
        item.request.seconds = item.seconds
        out.append(item.total)
        item.hidden = None
    return out


# ------------------------------------------------------------------ staging layers from disk


class DiskStager:
    """Per pass: size a :class:`LayerStage` for the pass's largest query, stage layer after layer.

    VRAM goes first to the largest query's block-mass buffer (``ceil(length/64) x rows`` fp32,
    2.8 GiB for a 280-token query at 10M) and ``temps_bytes`` of kernel temporaries; the stage
    gets the rest of ``vram_bytes`` and spills to pinned RAM.  With ``prefetch`` the next
    layer's file is read into the page cache while the current one is in use.  ``after_pass``
    (e.g. re-reading the model file into the page cache) runs when a pass is over.
    """

    def __init__(
        self,
        files,
        length: int,
        *,
        device,
        vram_bytes: int,
        temps_bytes: int = 2 * 2**30,
        prefetch: bool = True,
        after_pass: Callable[[], None] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.files = files
        self.length = int(length)
        self.device = device
        self.vram_bytes = int(vram_bytes)
        self.temps_bytes = int(temps_bytes)
        self.prefetch = bool(prefetch)
        self.after_pass = after_pass
        self.log = log
        self.stage: LayerStage | None = None
        self.prefetcher: LayerPrefetcher | None = None
        self.passes: list[dict] = []

    def begin(self, requests: Sequence[LocateRequest]) -> None:
        blocks = -(-self.length // BLOCK)
        rows = max(len(r.query_ids) for r in requests) * 16
        lbm = blocks * rows * 4
        per_slot = LatentKVCache.bytes_per_token(1, self.files.kv_dtype)
        gpu_slots = max(0, min(self.length, (self.vram_bytes - lbm - self.temps_bytes) // per_slot))
        began = time.perf_counter()
        self.stage = LayerStage(length=self.length, gpu_tokens=gpu_slots, kv_dtype=self.files.kv_dtype, device=self.device)
        self.passes.append({"gpu_slots": int(gpu_slots), "host_slots": int(self.length - gpu_slots),
                            "lbm_gib": round(lbm / 2**30, 2), "alloc_seconds": round(time.perf_counter() - began, 1)})
        if self.log is not None:
            self.log(f"  stage: {gpu_slots:,} slots in VRAM, {self.length - gpu_slots:,} pinned "
                     f"(largest query {rows // 16} tokens, block mass {lbm / 2**30:.2f} GiB)")
        if self.prefetch:
            self.prefetcher = LayerPrefetcher(self.files, self.length)
            self.prefetcher.start(0)

    def layer(self, layer: int) -> LayerStage:
        assert self.stage is not None
        if self.prefetcher is not None:
            if self.prefetcher.layer != layer:  # a resumed pass starts past layer 0
                self.prefetcher.stop()
            else:
                self.prefetcher.wait()
            self.stage.fill(self.files, layer, self.length, buffered=True)
            self.prefetcher.start(layer + 1)
        else:
            self.stage.fill(self.files, layer, self.length)
        return self.stage

    def end(self) -> None:
        if self.prefetcher is not None:
            self.prefetcher.stop()
            self.passes[-1]["prefetch_seconds"] = round(self.prefetcher.seconds, 1)
            self.prefetcher = None
        if self.stage is not None:
            self.passes[-1]["fill_seconds"] = round(self.stage.fill_seconds, 1)
            self.passes[-1]["read_seconds"] = round(self.stage.read_seconds, 1)
            self.stage.free()
            self.stage = None
        torch.cuda.empty_cache()
        if self.after_pass is not None:
            began = time.perf_counter()
            self.after_pass()
            self.passes[-1]["after_seconds"] = round(time.perf_counter() - began, 1)


# ------------------------------------------------------------------ question threads


class LazyBaseline:
    """Stands in for the neutral baseline until the first pass has computed it."""


LAZY = LazyBaseline()


@dataclass
class _Ticket:
    request: LocateRequest
    done: threading.Event = field(default_factory=threading.Event)
    result: torch.Tensor | None = None
    companions: list[LocateRequest] = field(default_factory=list)


def _companion(query_ids) -> LocateRequest | None:
    """The locate ``feedback_locate_and_reread`` will ask for right after this one, if any.

    From round 2 on it locates ``query`` (question + answer) and then ``final_query``
    ("Answer: ..." with ``score_tokens=final_rows``).  Both were built from the previous
    round's answer before either is located, so they can share a pass - two passes per
    round is two reads of a 165 GiB cache.  Read off the caller's frame; a wrong guess only
    costs an extra locate (the real request then misses the memo and takes the next pass).
    """

    frame = sys._getframe(2)
    if frame.f_code.co_name != "feedback_locate_and_reread":
        return None
    local = frame.f_locals
    if local.get("query") is not query_ids or not local.get("round_index") or not local.get("follow_final"):
        return None
    final = local.get("final_query")
    if not final:
        return None
    rows = local.get("final_rows")
    return LocateRequest([int(t) for t in final], local.get("reduce", "sum"),
                         None if rows is None else [int(t) for t in rows])


class BatchedScorer:
    """Run question threads in lockstep so that their locates share passes over the cache.

    ``run(workers)`` starts one thread per callable.  Inside them,
    ``latent_reread.score_blocks(session, ...)`` on this scorer's session waits for a pass
    (any other session - the short re-read contexts - goes to the original function).  One
    thread at a time holds :attr:`gpu` (the question code itself runs as written, just never
    concurrently); a pass starts when every live thread waits for a locate.  The neutral
    baseline rides along in the first pass and replaces :data:`LAZY` wherever a thread
    passes it.  ``memo_dir`` keeps every pass's masses (``<key>.npy``) so a restarted run
    gets them back without staging anything.
    """

    def __init__(
        self,
        session,
        *,
        stage_layer: Callable[[int], object] | None = None,
        stager: DiskStager | None = None,
        memo_dir: str,
        salt: str,
        baseline_ids: Sequence[int] | None = None,
        baseline_reduce: str = "max",
        point: Callable[[], None] | None = None,
        log: Callable[[str], None] = print,
        locate_options: dict | None = None,
    ) -> None:
        if (stage_layer is None) == (stager is None):
            raise ValueError("give exactly one of stage_layer and stager")
        self.session = session
        self.stage_layer = stage_layer
        self.stager = stager
        self.memo_dir = memo_dir
        self.salt = salt
        self.point = point
        self.log = log
        self.locate_options = dict(locate_options or {})
        os.makedirs(memo_dir, exist_ok=True)
        self.gpu = threading.Lock()
        self.cond = threading.Condition()
        self.pending: list[_Ticket] = []
        self.alive = 0
        self.waiting = 0
        self.passes: list[dict] = []
        self.memo_hits = 0
        self.companions = 0
        self.pair_final = True
        self.baseline: torch.Tensor | None = None
        self._baseline_request = (
            None if baseline_ids is None else LocateRequest(list(baseline_ids), baseline_reduce, None)
        )
        if self._baseline_request is not None:
            memo = self._memo_get(self._baseline_request)
            if memo is not None:
                self.baseline = memo
        self._original_score_blocks = latent_reread.score_blocks

    # -------------------------------------------------------------- memo

    def _memo_path(self, request: LocateRequest) -> str:
        return os.path.join(self.memo_dir, request.key(self.salt) + ".npy")

    def _memo_get(self, request: LocateRequest) -> torch.Tensor | None:
        path = self._memo_path(request)
        if not os.path.exists(path):
            return None
        return torch.from_numpy(np.load(path)).to(self.session.device)

    def _memo_put(self, request: LocateRequest, mass: torch.Tensor) -> None:
        path = self._memo_path(request)
        temporary = path + ".tmp.npy"
        np.save(temporary, mass.detach().cpu().numpy())
        os.replace(temporary, path)

    # -------------------------------------------------------------- the hook

    def score_blocks(
        self,
        session,
        query_ids: Sequence[int],
        *,
        reduce: str = "sum",
        baseline: torch.Tensor | None = None,
        sink: int = 64,
        contrast_mode: str = "difference",
        score_tokens: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """``latent_reread.score_blocks`` with the locate taken from a shared pass."""

        if session is not self.session:
            return self._original_score_blocks(
                session, query_ids, reduce=reduce, baseline=baseline, sink=sink,
                contrast_mode=contrast_mode, score_tokens=score_tokens,
            )
        request = LocateRequest(
            [int(t) for t in query_ids], reduce, None if score_tokens is None else [int(t) for t in score_tokens]
        )
        companion = _companion(query_ids) if self.pair_final else None
        mass = self.locate(request, companion)
        scores = mass.clone()
        if baseline is not None:
            if isinstance(baseline, LazyBaseline):
                if self.baseline is None:
                    raise RuntimeError("the neutral baseline has not been computed")
                baseline = self.baseline
            scores = latent_reread.contrast(scores, baseline, contrast_mode)
        scores[: sink // BLOCK] = float("-inf")
        return scores

    def locate(self, request: LocateRequest, companion: LocateRequest | None = None) -> torch.Tensor:
        memo = self._memo_get(request)
        if memo is not None and (self._baseline_request is None or self.baseline is not None):
            self.memo_hits += 1
            return memo
        ticket = _Ticket(request)
        if companion is not None and not os.path.exists(self._memo_path(companion)):
            ticket.companions.append(companion)
            self.companions += 1
        self.gpu.release()
        try:
            with self.cond:
                self.pending.append(ticket)
                self.waiting += 1
                self.cond.notify_all()
            ticket.done.wait()
        finally:
            self.gpu.acquire()
        if ticket.result is None:
            raise RuntimeError("the locate pass failed")
        return ticket.result

    # -------------------------------------------------------------- driving

    def run(self, workers: Sequence[Callable[[], object]]) -> list[object]:
        """Run every worker in a thread with the hook installed; returns their results in order."""

        results: list[object] = [None] * len(workers)
        errors: list[BaseException | None] = [None] * len(workers)

        def body(number: int, work: Callable[[], object]) -> None:
            self.gpu.acquire()
            try:
                results[number] = work()
            except BaseException as error:  # noqa: BLE001
                errors[number] = error
            finally:
                self.gpu.release()
                with self.cond:
                    self.alive -= 1
                    self.cond.notify_all()

        latent_reread.score_blocks = self.score_blocks
        try:
            with self.cond:
                self.alive = len(workers)
            threads = [
                threading.Thread(target=body, args=(number, work), name=f"question-{number}", daemon=True)
                for number, work in enumerate(workers)
            ]
            for thread in threads:
                thread.start()
            while True:
                with self.cond:
                    while not (self.alive == 0 or (self.pending and self.waiting == self.alive)):
                        self.cond.wait(timeout=5.0)
                    if self.alive == 0 and not self.pending:
                        break
                    tickets, self.pending = self.pending, []
                self._pass(tickets)
            for thread in threads:
                thread.join()
        finally:
            latent_reread.score_blocks = self._original_score_blocks
        for error in errors:
            if error is not None:
                raise error
        return results

    def _pass(self, tickets: list[_Ticket]) -> None:
        with self.gpu:
            unique: dict[str, LocateRequest] = {}
            for ticket in tickets:
                unique.setdefault(ticket.request.key(self.salt), ticket.request)
                for companion in ticket.companions:
                    unique.setdefault(companion.key(self.salt), companion)
            # in key order: the threads reach a pass in whatever order they are scheduled, and a
            # resumed run must rebuild the same batch to find the pass's saved layers
            batch = [unique[key] for key in sorted(unique)]
            with_baseline = self.baseline is None and self._baseline_request is not None
            if with_baseline:
                batch.append(self._baseline_request)
            rows = sum(len(r.query_ids) for r in batch)
            self.log(f"pass {len(self.passes) + 1}: {len(batch)} locates, {rows} query tokens")
            began = time.perf_counter()
            stage_seconds = [0.0]

            def progress(layer: int, staged: float, elapsed: float) -> None:
                stage_seconds[0] += staged
                if layer in (0, 6, 13, 20, 26):
                    self.log(f"  layer {layer + 1}/27, {elapsed / 60:.1f} min (staging {stage_seconds[0] / 60:.1f} min)")

            try:
                if self.stager is not None:
                    self.stager.begin(batch)
                    try:
                        masses = locate_many(self.session, batch, stage_layer=self.stager.layer, point=self.point,
                                             progress=progress, resume_dir=self.memo_dir, salt=self.salt,
                                             locate_options=self.locate_options)
                    finally:
                        self.stager.end()
                else:
                    masses = locate_many(self.session, batch, stage_layer=self.stage_layer, point=self.point,
                                         progress=progress, resume_dir=self.memo_dir, salt=self.salt,
                                             locate_options=self.locate_options)
            except BaseException:
                with self.cond:
                    self.waiting -= len(tickets)
                for ticket in tickets:
                    ticket.done.set()
                raise
            for request, mass in zip(batch, masses):
                self._memo_put(request, mass)
            if with_baseline:
                self.baseline = masses[-1]
            by_key = {request.key(self.salt): mass for request, mass in zip(batch, masses)}
            seconds = time.perf_counter() - began
            self.passes.append({
                "locates": len(batch), "query_tokens": rows, "seconds": round(seconds, 1),
                "staging_seconds": round(stage_seconds[0], 1),
                "per_locate_seconds": [round(r.seconds, 1) for r in batch],
            })
            self.log(f"pass {len(self.passes)} done in {seconds / 60:.1f} min")
        with self.cond:
            self.waiting -= len(tickets)
        for ticket in tickets:
            ticket.result = by_key[ticket.request.key(self.salt)]
            ticket.done.set()
