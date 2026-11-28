"""Batched decode of many sequences on one GPU for the fast Qwen3.5 path.

One :class:`~deepinfer.qwen35.fast.FastQwen35` holds the weights (its GEMV layout, nothing copied);
:class:`BatchDecoder` adds per-sequence state for ``B`` slots and decodes all of them one token per
step.  A step reads every weight once for all ``B`` tokens, so it is bound by arithmetic, not by the
weight read that caps one sequence at ~29 tok/s on an A2: the matrices go through the W4A16
tensor-core GEMM of :mod:`batch_kernels` (``GemmPlan3``), the gated delta-net and the attention through
their one-token kernels with the sequence index on the grid.  The whole step is one CUDA graph.

Prompts are prefilled one at a time by the single-sequence path (``FastQwen35.prefill``) and their
state copied into a slot.  Greedy decoding only (temperature 0); ties go to the lower token id, as in
the single-sequence sampler.

Numerics differ from the single-sequence decode: activations go to the GEMMs as fp16 (not int8) and
weights are dequantized to fp16 on the fly, the way the prefill path computes - so a batched sequence
follows its single-stream run token for token except where two tokens nearly tie.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import torch

from . import batch_kernels as BK
from . import kernels as K
from . import ops

ATT_CHUNK = 32
ATT_SPLITS = 8


class BatchDecoder:
    def __init__(self, fast, batch: int, ctx: int, *, graphs: bool = True) -> None:
        if fast.mtp is not None:
            raise ValueError("load the model with enable_draft=False for batched decode")
        if fast.kv_q8:
            raise ValueError("batched decode keeps fp16 K/V: load with kv_cache='f16'")
        if not 0 < batch <= 64:
            raise ValueError("1..64 sequences")
        self.f = fast
        f, dev = fast, fast.device
        self.B, self.ctx, self.device = int(batch), int(ctx), dev
        self.cfg, self.gdn, self.att = f.cfg, f.gdn, f.att
        self.eps = float(f.cfg.rms_eps)
        B, D, FF = self.B, f.D, f.FF
        f32 = dict(dtype=torch.float32, device=dev)
        f16 = dict(dtype=torch.float16, device=dev)
        g, a = self.gdn, self.att
        # per-sequence state
        self.S = {l.idx: torch.zeros(B, g.nv, 128, 128, **f32) for l in f.layers if not l.full}
        self.conv = {l.idx: torch.zeros(2, B, 3, g.conv_dim, **f32) for l in f.layers if not l.full}
        self.kc = {l.idx: torch.zeros(B, self.ctx, a.nkv, 256, **f16) for l in f.layers if l.full}
        self.vc = {l.idx: torch.zeros(B, self.ctx, a.nkv, 256, **f16) for l in f.layers if l.full}
        self.pos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.ctl = torch.zeros(4, dtype=torch.int32, device=dev)
        self.ids = torch.zeros(B, dtype=torch.int64, device=dev)
        # prompts fed through the step itself (generate_batched): the token after position p is forced to
        # prompt[b][p + 1] while p + 1 < plen[b]; plen = 0 (load / generate) forces nothing
        self.prompt = torch.zeros(B, self.ctx, dtype=torch.int64, device=dev)
        self.plen = torch.zeros(B, dtype=torch.int32, device=dev)
        # activations
        self.x = torch.zeros(B, D, **f32)
        self.xp_hid = torch.zeros(B, D, **f16)
        self.xp_ff = torch.zeros(B, FF, **f16)
        self.xp_v = torch.zeros(B, g.value_dim, **f16)
        self.xp_att = torch.zeros(B, a.nq * 256, **f16)
        self.qg = torch.zeros(B, a.nq * 512, **f32)
        self.kr = torch.zeros(B, a.nkv * 256, **f32)
        self.vr = torch.zeros(B, a.nkv * 256, **f32)
        self.qrot = torch.zeros(B, a.nq, 256, **f32)
        self.ao = torch.zeros(B, a.nq * 256, **f32)
        self.qkv = torch.zeros(B, g.conv_dim, **f32)
        self.z = torch.zeros(B, g.value_dim, **f32)
        self.beta = torch.zeros(B, g.nv, **f32)
        self.alpha = torch.zeros(B, g.nv, **f32)
        self.go = torch.zeros(B, g.value_dim, **f32)
        self.gt = torch.zeros(B, FF, **f32)
        self.ut = torch.zeros(B, FF, **f32)
        self.logits = torch.zeros(B, f.vocab, **f32)
        self.pm = torch.zeros(B * a.nkv * ATT_SPLITS * 4, **f32)
        self.pl = torch.zeros(B * a.nkv * ATT_SPLITS * 4, **f32)
        self.po = torch.zeros(B * a.nkv * ATT_SPLITS * 4 * 256, **f32)
        # GEMM plans (one launch per quant type and input)
        self.ws = BK.Workspace(dev)
        self.plans = [self._layer_plans(layer) for layer in f.layers]
        self.head_plans = self._group([(f.head, self.logits, False)])
        self.use_graphs = graphs
        self.graph: torch.cuda.CUDAGraph | None = None
        self.active = 0
        self.steps = 0

    def _group(self, items) -> list:
        by_type: dict[int, list] = {}
        for qt, out, acc in items:
            by_type.setdefault(qt.qtype, []).append((qt, out, acc))
        plans = []
        for group in by_type.values():
            for i in range(0, len(group), BK.GemmPlan7.MAX_SEG):
                plans.append(BK.GemmPlan7(group[i:i + BK.GemmPlan7.MAX_SEG], self.device, workspace=self.ws))
        return plans

    def _layer_plans(self, layer) -> dict:
        m = layer.mats
        if layer.full:
            inp = self._group([(m["attn_q"], self.qg, False), (m["attn_k"], self.kr, False),
                               (m["attn_v"], self.vr, False)])
            out = self._group([(m["attn_output"], self.x, True)])
        else:
            inp = self._group([(m["attn_qkv"], self.qkv, False), (m["attn_gate"], self.z, False),
                               (m["ssm_beta"], self.beta, False), (m["ssm_alpha"], self.alpha, False)])
            out = self._group([(m["ssm_out"], self.x, True)])
        gu = self._group([(layer.gate, self.gt, False), (layer.up, self.ut, False)])
        dn = self._group([(layer.down, self.x, True)])
        return {"in": inp, "out": out, "gu": gu, "down": dn}

    # ------------------------------------------------------------------ the step
    def _issue_step(self) -> None:
        f, B, eps, a, g = self.f, self.B, self.eps, self.att, self.gdn
        f._embed(self.ids, B, self.x)
        for layer, plans in zip(f.layers, self.plans):
            v = layer.vecs
            BK.to_xp2(self.x, self.xp_hid, B, norm_w=layer.attn_norm, eps=eps)
            for plan in plans["in"]:
                plan(self.xp_hid, B)
            if layer.full:
                BK.launch("battn_prep", (a.nq + a.nkv, B), 256,
                          (K.ptr(self.qg), K.ptr(self.kr), K.ptr(self.vr), K.ptr(v["attn_q_norm"]),
                           K.ptr(v["attn_k_norm"]), np.float32(eps), np.float32(self.cfg.rope_base),
                           np.int32(self.cfg.rope_dim), K.ptr(self.pos), np.int32(a.nq), np.int32(self.ctx),
                           K.ptr(self.qrot), K.ptr(self.kc[layer.idx]), K.ptr(self.vc[layer.idx])))
                BK.launch("battn_decode", (a.nkv, ATT_SPLITS, B), 256,
                          (K.ptr(self.qrot), K.ptr(self.kc[layer.idx]), K.ptr(self.vc[layer.idx]), K.ptr(self.pos),
                           np.int32(self.ctx), np.int32(ATT_CHUNK), np.float32(1.0 / 16.0), K.ptr(self.pm),
                           K.ptr(self.pl), K.ptr(self.po)))
                BK.launch("battn_combine", (a.nq, B), 256,
                          (K.ptr(self.pm), K.ptr(self.pl), K.ptr(self.po), np.int32(ATT_SPLITS), K.ptr(self.qg),
                           K.ptr(self.ao)))
                BK.to_xp2(self.ao, self.xp_att, B)
                for plan in plans["out"]:
                    plan(self.xp_att, B)
            else:
                BK.launch("bgdn_step", (g.nv, B), 128,
                          (K.ptr(self.qkv), K.ptr(self.z), K.ptr(self.beta), K.ptr(self.alpha), K.ptr(v["conv"]),
                           K.ptr(v["ssm_a"]), K.ptr(v["dt_bias"]), K.ptr(v["ssm_norm"]), np.float32(eps),
                           K.ptr(self.S[layer.idx]), K.ptr(self.conv[layer.idx]), K.ptr(self.ctl),
                           np.int32(g.nk), np.int32(B), K.ptr(self.go)))
                BK.to_xp2(self.go, self.xp_v, B)
                for plan in plans["out"]:
                    plan(self.xp_v, B)
            BK.to_xp2(self.x, self.xp_hid, B, norm_w=layer.post_norm, eps=eps)
            for plan in plans["gu"]:
                plan(self.xp_hid, B)
            BK.to_xp2(self.gt, self.xp_ff, B, x2=self.ut)
            for plan in plans["down"]:
                plan(self.xp_ff, B)
        BK.to_xp2(self.x, self.xp_hid, B, norm_w=f.out_norm, eps=eps)
        for plan in self.head_plans:
            plan(self.xp_hid, B)
        BK.argmax_rows(self.logits, B, self.ids)
        BK.launch("bforce", (B + 255) // 256, 256, (K.ptr(self.ids), K.ptr(self.pos), K.ptr(self.prompt),
                                                   K.ptr(self.plen), np.int32(self.ctx), np.int32(B)))
        BK.launch("badvance", (B + 255) // 256, 256, (K.ptr(self.pos), np.int32(B), K.ptr(self.ctl)))

    def capture(self) -> None:
        """Capture one step as a CUDA graph.  Call it before loading sequences: the warm-up and the capture
        run on whatever the slots hold (only positions, step counter and ids are put back - cloning the
        delta-net state would take as much memory again), and ``load`` overwrites a slot's state anyway."""
        saved = [(t, t.clone()) for t in [self.pos, self.ctl, self.ids]]
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._issue_step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        for t, v in saved:
            t.copy_(v)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._issue_step()
        torch.cuda.synchronize()
        for t, v in saved:
            t.copy_(v)
        self.graph = graph

    def step(self) -> None:
        if self.graph is not None:
            self.graph.replay()
        else:
            self._issue_step()
        self.steps += 1

    # ------------------------------------------------------------------ sequences
    @torch.no_grad()
    def load(self, slot: int, prompt_ids: Sequence[int]) -> int:
        """Prefill ``prompt_ids`` into ``slot`` with the single-sequence path; returns its first token."""
        f = self.f
        n = len(prompt_ids)
        if n + 1 >= self.ctx:
            raise ValueError("prompt does not fit the batch context")
        f.prefill(list(prompt_ids), mtp=False)
        par = int(self.ctl[0].item()) & 1
        for layer in f.layers:
            if layer.full:
                kv = f.kv[layer.idx]
                self.kc[layer.idx][slot, :n].copy_(kv.k[:n])
                self.vc[layer.idx][slot, :n].copy_(kv.v[:n])
            else:
                self.S[layer.idx][slot].copy_(f.S[layer.idx][f.slot % f.slots.nss])
                self.conv[layer.idx][par, slot].copy_(f.conv[layer.idx][f.slot % f.slots.nsc])
        first = int(f.logits[0].argmax().item())
        self.pos[slot] = n
        self.ids[slot] = first
        return first

    @torch.no_grad()
    def generate_batched(self, prompts: Sequence[Sequence[int]], steps: int) -> tuple[list[list[int]], dict]:
        """Greedy with the prompts prefilled by the batched step itself (one token per sequence per step,
        the next prompt token forced in place of the argmax): no single-sequence prefill at all.  Runs
        max(len) - 1 + ``steps`` steps from empty state; every sequence gets at least ``steps`` new tokens
        (one with a shorter prompt starts generating earlier and gets more)."""
        B = self.B
        if len(prompts) != B:
            raise ValueError(f"need exactly {B} prompts")
        lens = [len(p) for p in prompts]
        lmax = max(lens)
        total = lmax - 1 + steps
        if min(lens) < 1 or total + 1 >= self.ctx:
            raise ValueError("prompts must be non-empty and fit the batch context")
        if self.use_graphs and self.graph is None:
            self.capture()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for tns in (*self.S.values(), *self.conv.values()):
            tns.zero_()
        self.pos.zero_()
        self.ctl.zero_()
        rows = torch.zeros(B, self.ctx, dtype=torch.int64)
        for i, p in enumerate(prompts):
            rows[i, :len(p)] = torch.tensor(list(p), dtype=torch.int64)
        self.prompt.copy_(rows)
        self.plen.copy_(torch.tensor(lens, dtype=torch.int32))
        self.ids.copy_(rows[:, 0])
        history = torch.empty(total, B, dtype=torch.int64, device=self.device)
        for s in range(total):
            self.step()
            history[s].copy_(self.ids)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        self.plen.zero_()
        hist = history.cpu().tolist()
        outs = [[hist[s][i] for s in range(lens[i] - 1, total)] for i in range(B)]
        generated = sum(len(o) for o in outs)
        stats = {"batch": B, "steps": total, "prompt_tokens": lens, "prefill": "batched",
                 "wall_s": round(t1 - t0, 3), "generated_tokens": generated,
                 "generated_tok_s": round(generated / (t1 - t0), 1),
                 "processed_tok_s": round(total * B / (t1 - t0), 1),
                 "step_ms": round(1000 * (t1 - t0) / total, 2), "t_decode": (t0, t1)}
        return outs, stats

    @torch.no_grad()
    def generate(self, prompts: Sequence[Sequence[int]], steps: int) -> tuple[list[list[int]], dict]:
        """Greedy: every prompt gets its first token from prefill and ``steps`` more from batched steps."""
        if len(prompts) != self.B:
            raise ValueError(f"need exactly {self.B} prompts")
        if self.use_graphs and self.graph is None:
            self.capture()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = [[self.load(i, p)] for i, p in enumerate(prompts)]
        torch.cuda.synchronize()
        t1 = t2 = time.perf_counter()
        host = torch.empty(self.B, dtype=torch.int64, pin_memory=True)
        history = torch.empty(steps, self.B, dtype=torch.int64, device=self.device)
        for s in range(steps):
            self.step()
            history[s].copy_(self.ids)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        rows = history.cpu().tolist()
        for s in range(steps):
            for i in range(self.B):
                outs[i].append(rows[s][i])
        del host
        stats = {"batch": self.B, "steps": steps, "prefill_s": round(t1 - t0, 3),
                 "decode_s": round(t3 - t2, 3), "decode_tokens": steps * self.B,
                 "decode_tok_s": round(steps * self.B / (t3 - t2), 1),
                 "step_ms": round(1000 * (t3 - t2) / steps, 2), "t_decode": (t2, t3)}
        return outs, stats
