"""Ling-3.0 runtime (baseline): the reference math with device-resident weights, int4 expert banks and caches.

This is the first end-to-end path (chat template, tool calls, web search, server) and the parity anchor for
the fused kernels that replace its hot spots.  Experts:

* every MoE layer's int4 experts are stacked (``gate|up`` packed ``[E, 2F, D/8]`` + scales, ``down``);
* layers are made device-resident in order until ``expert_budget_gib`` is used; the rest stay in pinned host
  memory and only the experts a step routes to are gathered (pinned staging) and copied in;
* int4 -> bf16 dequantisation runs as a Triton kernel on CUDA / MUSA and falls back to torch elsewhere.

Prefix reuse: after each request the KDA states (recurrent + conv) are snapshotted at the end of the sequence;
the next request continues from that point when its prompt starts with the previous prompt + reply, and the MLA
latent caches are simply truncated to the shared prefix otherwise (KDA then restarts from the nearest snapshot).
Requests can name checkpoints (the end of the system prompt, the end of the last user message) to snapshot on
the way; the first one also goes into a small host-memory prefix cache shared by all conversations.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

from .attn import causal_attention
from .config import Ling3Config
from .int4 import dequant_int4
from .moe import grouped_moe
from .reference import Ling3Cache, Ling3Reference, linear, rmsnorm, route, swiglu
from .weights import CheckpointReader


# ----------------------------------------------------------------------------------------------- dequant
try:                                    # module level: @triton.jit resolves `tl` among the module globals
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = tl = None

if triton is not None:
    @triton.jit
    def _deq_int4_kernel(q, s, out, n_words, CW: tl.constexpr, SW: tl.constexpr, GW: tl.constexpr,
                         BLOCK: tl.constexpr):
        """One lane = one int32 word = 8 contiguous outputs (so loads and stores are coalesced).
        ``q`` is ``[R, CW]`` packed words, ``s`` ``[R, SW]`` scales, ``GW`` words share a scale."""
        w = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = w < n_words
        word = tl.load(q + w, mask=m, other=0)
        sc = tl.load(s + (w // CW) * SW + (w % CW) // GW, mask=m, other=0.0).to(tl.float32)
        nib = ((word[:, None] >> (tl.arange(0, 8) * 4).to(tl.int32)[None, :]) & 15) - 8
        val = nib.to(tl.float32) * sc[:, None]
        tl.store(out + w[:, None] * 8 + tl.arange(0, 8)[None, :], val.to(out.dtype.element_ty), mask=m[:, None])


def _triton_dequant():
    if triton is None:
        return None
    kernel = _deq_int4_kernel

    def run(q: torch.Tensor, s: torch.Tensor, group: int, dtype) -> torch.Tensor:
        q, s = q.contiguous(), s.contiguous()
        out = torch.empty(*q.shape[:-1], q.shape[-1] * 8, device=q.device, dtype=dtype)
        qf = q.reshape(-1, q.shape[-1])
        n = qf.numel()
        BLOCK = 512
        kernel[(triton.cdiv(n, BLOCK),)](qf, s.reshape(-1, s.shape[-1]), out, n, CW=q.shape[-1],
                                         SW=s.shape[-1], GW=group // 8, BLOCK=BLOCK, num_warps=4)
        return out
    return run


_TRITON_DEQ = None


def int4_dequant(q: torch.Tensor, s: torch.Tensor, group: int, dtype=torch.bfloat16) -> torch.Tensor:
    global _TRITON_DEQ
    if q.device.type in ("cuda", "musa"):
        if _TRITON_DEQ is None:
            _TRITON_DEQ = _triton_dequant() or False
        if _TRITON_DEQ:
            return _TRITON_DEQ(q, s, group, dtype)
    return dequant_int4(q, s, group, dtype)


# ----------------------------------------------------------------------------------------------- experts
class ExpertBank:
    def __init__(self, cfg: Ling3Config, get: Callable[[str], torch.Tensor], device, budget_gib: float | None,
                 log=print, release: Callable[[], None] | None = None):
        self.cfg, self.device = cfg, torch.device(device)
        self.layers: dict[int, tuple[torch.Tensor, ...]] = {}
        self.on_device: set[int] = set()
        self._stage: list[torch.Tensor] | None = None          # one pinned staging set shared by all layers
        self._tables: dict[int, tuple[torch.Tensor, ...]] = {}
        budget = float("inf") if budget_gib is None else budget_gib * 2 ** 30
        used = 0
        pin = self.device.type != "cpu"
        t0 = time.time()
        moe = [i for i in range(cfg.num_hidden_layers + cfg.num_nextn_predict_layers) if cfg.is_moe(i)]
        for i in moe:
            p = f"model.layers.{i}.mlp.experts."
            E = cfg.num_experts
            gu_q = torch.stack([torch.cat([get(p + f"{e}.gate_proj.weight_packed"),
                                           get(p + f"{e}.up_proj.weight_packed")]) for e in range(E)])
            gu_s = torch.stack([torch.cat([get(p + f"{e}.gate_proj.weight_scale"),
                                           get(p + f"{e}.up_proj.weight_scale")]) for e in range(E)])
            d_q = torch.stack([get(p + f"{e}.down_proj.weight_packed") for e in range(E)])
            d_s = torch.stack([get(p + f"{e}.down_proj.weight_scale") for e in range(E)])
            ts = (gu_q, gu_s, d_q, d_s)
            size = sum(t.numel() * t.element_size() for t in ts)
            if self.device.type != "cpu" and used + size <= budget:
                ts = tuple(t.to(self.device) for t in ts)
                self.on_device.add(i)
                used += size
            elif pin:
                ts = tuple(t.pin_memory() for t in ts)
            self.layers[i] = ts
            if release is not None and len(self.layers) % 8 == 0:
                release()                                    # drop the checkpoint pages already copied
            if log and (len(self.layers) % 8 == 0 or i == moe[-1]):
                log(f"[ling3] experts: {len(self.layers)}/{len(moe)} layers, {len(self.on_device)} on device "
                    f"({used / 2**30:.1f} GiB), {time.time() - t0:.0f} s")

    def tables(self, layer: int) -> tuple[torch.Tensor, ...]:
        """int64 per-expert addresses of (gu_q, gu_s, d_q, d_s) for the fused decode kernels; host-resident
        layers are read in place over PCIe (pinned memory is device-addressable under UVA)."""
        t = self._tables.get(layer)
        if t is None:
            from .kernels import pointer_table
            t = self._tables[layer] = tuple(pointer_table(x, self.device) for x in self.layers[layer])
        return t

    def fetch_layer(self, layer: int) -> tuple[torch.Tensor, ...]:
        """The whole layer's int4 tensors on the device (one 1.4 GiB copy for a host-resident layer).

        For a prefill chunk most experts are routed to anyway, and one bulk copy from pinned memory runs at
        PCIe speed, while selecting experts on the host is a single-threaded copy per expert group (the
        trainer measured 546 -> 84 s per step from this change)."""
        ts = self.layers[layer]
        if layer in self.on_device or self.device.type == "cpu":
            return ts
        return tuple(t.to(self.device, non_blocking=True) for t in ts)

    def gather(self, layer: int, experts: torch.Tensor):
        """Selected experts' int4 tensors on the device: (gu_q, gu_s, d_q, d_s) with leading dim len(experts)."""
        ts = self.layers[layer]
        if layer in self.on_device:
            return tuple(t.index_select(0, experts) for t in ts)
        idx = experts.cpu()
        n = idx.numel()
        if self.device.type == "cpu":
            return tuple(t.index_select(0, idx) for t in ts)
        stage = self._stage
        if stage is None or stage[0].shape[0] < n:
            cap = max(n, 16)
            stage = [torch.empty((cap, *t.shape[1:]), dtype=t.dtype, pin_memory=True) for t in ts]
            self._stage = stage
        out = []
        for t, buf in zip(ts, stage):
            torch.index_select(t, 0, idx, out=buf[:n])
            out.append(buf[:n].to(self.device))           # synchronous: the staging set is reused next layer
        return tuple(out)


# ----------------------------------------------------------------------------------------------- model
class _PrefixedDict:
    """Namespaces cache entries of extra Sandwich Loop passes under (pass_idx, layer) so KV/KDA never collide."""
    def __init__(self, store: dict, pass_idx: int):
        self._store = store
        self._p = pass_idx

    def get(self, layer: int, default=None):
        return self._store.get((self._p, layer), default)

    def __setitem__(self, layer: int, value) -> None:
        self._store[(self._p, layer)] = value

    def __contains__(self, layer: int) -> bool:
        return (self._p, layer) in self._store


class _LoopPassCache:
    def __init__(self, base: Ling3Cache, pass_idx: int):
        self.pos = base.pos
        self.mla = _PrefixedDict(base.mla, pass_idx)
        self.kda = _PrefixedDict(base.kda, pass_idx)


class _Model(Ling3Reference):
    """Reference math with banked int4 experts and chunked MLA prefill; with ``fast`` the single-token decode
    of KDA and MoE layers runs the fused Triton kernels (:mod:`deepinfer.ling3.kernels`)."""

    # From this many tokens on, a host-resident MoE layer is copied in whole (1.4 GiB at PCIe speed, ~30-50 ms)
    # instead of gathering the routed experts on the host (~1.5 ms each, single-threaded): 8 tokens route to ~60.
    WHOLE_LAYER_TOKENS = 8

    def __init__(self, cfg, get, device, dtype, bank: ExpertBank | None, fast: bool = False):
        super().__init__(cfg, get, device, dtype)
        self.bank = bank
        self.fast = bool(fast) and self.device.type in ("cuda", "musa") and triton is not None
        self._fused: dict[int, dict] = {}
        self.elora: dict[int, dict[str, torch.Tensor]] = {}     # per-expert LoRA by layer (see load_adapter)
        self.escale = 1.0
        self.loop_cfg: tuple[int, int, int, float] | None = None
        self.loop_params: dict[str, torch.Tensor] = {}
        self.adaptive_loop: bool = True
        self.loop_early_exits: int = 0
        self.loop_executed_passes: int = 0
        if getattr(cfg, "has_loop", False):
            try:
                self.loop_params = {
                    k: self._get(f"model.loop.{k}").to(self.device, torch.float32).contiguous()
                    for k in ("alpha", "step_embed", "halt_w", "halt_b")
                }
                self.loop_cfg = (
                    int(cfg.loop_start),
                    int(cfg.loop_end),
                    int(cfg.loop_max_r),
                    float(cfg.loop_halt_threshold),
                )
            except KeyError:
                self.loop_cfg = None

    def load_adapter(self, ad: dict) -> dict:
        """Apply a LoRA (+ optional weight-tied Sandwich Loop) adapter while preserving 120B base shapes."""
        merged = 0
        for name, (a, b) in ad["lora"].items():
            wname = name + ".weight"
            w = self.w(wname)
            delta = b.to(w.device, torch.float32) @ a.to(w.device, torch.float32)
            self._cache[wname] = (w.float() + ad["scale"] * delta).to(w.dtype)
            merged += 1
        if ad["expert"] and self.bank is None:
            raise NotImplementedError("routed-expert LoRA needs the int4 expert bank")
        self.elora = {int(i): {n: t.to(self.device, self.dtype).contiguous() for n, t in d.items()}
                      for i, d in ad["expert"].items()}
        self.escale = float(ad["escale"])
        l_dict = ad.get("loop") or {}
        acfg = ad.get("config") or {}
        l_max_r = int(acfg.get("loop_max_r") or 1)
        l_start = int(acfg.get("loop_start") or 0)
        l_end = int(acfg.get("loop_end") or 0)
        l_thresh = float(acfg.get("loop_halt_threshold") or 0.85)
        if l_dict and l_max_r > 1 and 0 <= l_start < l_end <= self.cfg.num_hidden_layers:
            self.loop_params = {k: t.to(self.device, torch.float32).contiguous() for k, t in l_dict.items()}
            self.loop_cfg = (l_start, l_end, l_max_r, l_thresh)
        self._fused.clear()                                     # fused decode weights are built from merged ones
        return {
            "merged": merged,
            "expert_layers": sorted(self.elora),
            "loop_active": self.loop_cfg is not None,
        }

    def run_layers(self, ids: torch.Tensor, cache: Ling3Cache, chunked=True, layers: int | None = None):
        if self.loop_cfg is None or layers is not None:
            return super().run_layers(ids, cache, chunked, layers)
        l_start, l_end, l_max_r, l_thresh = self.loop_cfg
        B, T = ids.shape
        positions = (cache.pos + torch.arange(T, device=self.device)).expand(B, T)
        x = self.embed(ids)
        for i in range(self.cfg.num_hidden_layers):
            x = self.layer(i, x, cache, positions, chunked)
            if i == l_end - 1:
                # Check adaptive early-exit on single-token decode via init.ae ctrl_should_halt
                halted = False
                if self.adaptive_loop and B == 1 and T == 1 and "halt_w" in self.loop_params:
                    from deepinfer.moe import aether_ctrl
                    h_logit = F.linear(
                        x.reshape(1, -1).float(), self.loop_params["halt_w"], self.loop_params["halt_b"]
                    )
                    h_prob = float(torch.sigmoid(h_logit).item())
                    if aether_ctrl.available():
                        halted = aether_ctrl.should_halt(h_prob, 0, l_max_r - 1, l_thresh)
                    else:
                        halted = h_prob >= l_thresh
                if halted:
                    self.loop_early_exits += 1
                else:
                    for r in range(l_max_r - 1):
                        sub_cache = _LoopPassCache(cache, r + 1)
                        x_base = x
                        x_cur = x_base + self.loop_params["step_embed"][r].to(x.dtype)
                        for ci in range(l_start, l_end):
                            x_cur = self.layer(ci, x_cur, sub_cache, positions, chunked)
                        gate = torch.tanh(self.loop_params["alpha"][r]).to(x.dtype)
                        x = x_base + gate * (x_cur - x_base)
                        self.loop_executed_passes += 1
        cache.pos += T
        return rmsnorm(x, self.w("model.norm.weight"), self.cfg.rms_norm_eps)

    def _decode_step(self, h: torch.Tensor) -> bool:
        return self.fast and h.shape[0] == 1 and h.shape[1] == 1

    # ------------------------------------------------------------------------------------- fused decode
    def _kda_weights(self, layer: int) -> dict:
        d = self._fused.get(layer)
        if d is None:
            p = f"model.layers.{layer}.attention."
            w = torch.cat([self.w(p + n + ".weight") for n in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj",
                                                               "b_proj")]).contiguous()
            cw = torch.stack([self.w(p + n + ".weight").reshape(-1, self.cfg.short_conv_kernel_size).float()
                              for n in ("q_conv1d", "k_conv1d", "v_conv1d")]).contiguous()
            d = self._fused[layer] = {"w": w, "cw": cw}
        return d

    def kda(self, layer: int, h: torch.Tensor, cache: Ling3Cache, chunked: bool = True) -> torch.Tensor:
        st = cache.kda.get(layer)
        if not self._decode_step(h) or st is None or st[1] is None:
            return super().kda(layer, h, cache, chunked)
        from . import kernels as K
        cfg, p = self.cfg, f"model.layers.{layer}.attention."
        H, D = cfg.num_attention_heads, cfg.head_dim
        P = H * D
        fw = self._kda_weights(layer)
        proj = F.linear(h.view(1, -1), fw["w"])[0]                     # [5P + H] bf16, like 6 separate linears
        S = st[0].contiguous()
        conv = torch.stack([st[1][0], st[2][0], st[3][0]]).float().contiguous()
        conv_out = torch.empty_like(conv)
        o = K.kda_step(proj[:3 * P].view(3, P).contiguous(), proj[3 * P:4 * P].contiguous(),
                       proj[5 * P:].contiguous(), conv, conv_out, fw["cw"], self.w(p + "A_log").float().contiguous(),
                       self.w(p + "dt_bias").float().contiguous(), S[0], cfg.kda_lower_bound_effective)
        cache.kda[layer] = (S, conv_out[0:1], conv_out[1:2], conv_out[2:3])
        from .kda import gated_rmsnorm
        o = gated_rmsnorm(o.to(h.dtype).view(1, 1, H, D), proj[4 * P:5 * P].view(1, 1, H, D),
                          self.w(p + "o_norm.weight"), cfg.rms_norm_eps).to(h.dtype)
        return linear(o.reshape(1, 1, P), self.w(p + "o_proj.weight"))

    def _moe_fast(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        from . import kernels as K
        cfg, p = self.cfg, f"model.layers.{layer}.mlp."
        x = h.view(1, -1)
        g32 = self._fused.get(("gate", layer))
        if g32 is None:
            g32 = self._fused[("gate", layer)] = self.w(p + "gate.weight").float().contiguous()
        idx, wts = K.route_topk(x, g32, self.w(p + "gate.expert_bias"), cfg.n_group, cfg.topk_group,
                                cfg.num_experts_per_tok, cfg.routed_scaling_factor, cfg.norm_topk_prob)
        el = self.elora.get(layer)
        y = K.moe_int4(x, idx, wts, *self.bank.tables(layer), cfg.moe_intermediate_size, cfg.int4_group_size,
                       cfg.expert_limit(layer), lora=(el, self.escale) if el is not None else None).to(h.dtype)
        if cfg.num_shared_experts:
            y = y + swiglu(x, self.w(p + "shared_experts.gate_proj.weight"), self.w(p + "shared_experts.up_proj.weight"),
                           self.w(p + "shared_experts.down_proj.weight"), cfg.shared_limit(layer))
        return y.view(1, 1, -1)

    def moe(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        if self.bank is None:
            return super().moe(layer, h)
        if self._decode_step(h):
            return self._moe_fast(layer, h)
        cfg, p = self.cfg, f"model.layers.{layer}.mlp."
        B, T, D = h.shape
        x = h.reshape(-1, D)
        idx, wts = route(x, self.w(p + "gate.weight"), self.w(p + "gate.expert_bias"), cfg)
        g = cfg.int4_group_size
        el = self.elora.get(layer)
        used_aura = False
        if layer not in self.bank.on_device and el is None:
            from deepinfer.moe import aether_ctrl, aura_backend
            if aura_backend.has_ling3_int4():
                gu_q_h, gu_s_h, d_q_h, d_s_h = self.bank.layers[layer]
                prefer_host = self.device.type == "cpu"
                if not prefer_host:
                    layer_mb = max(1, int((gu_q_h.numel() * 4 + d_q_h.numel() * 4) // (1024 * 1024)))
                    prefer_host = aether_ctrl.ling3_prefer_host_moe(
                        int(x.shape[0]),
                        layer_bytes_mb=layer_mb,
                        cpu_threads=aura_backend.info()["active_threads"],
                    )
                if prefer_host:
                    moe_fn = (
                        aura_backend.deepgemm_ling3_moe
                        if (h.dtype != torch.float32 and aura_backend.has_deepgemm())
                        else aura_backend.ling3_int4_moe
                    )
                    y = moe_fn(
                        x, gu_q_h, gu_s_h, d_q_h, d_s_h, idx, wts,
                        group_size=g, swiglu_limit=cfg.expert_limit(layer),
                    ).to(h.dtype)
                    used_aura = True
        if not used_aura:
            whole = self.bank.fetch_layer(layer) if x.shape[0] >= self.WHOLE_LAYER_TOKENS else None

            def dequant(experts):
                if whole is not None:
                    e = experts.contiguous()                    # MUSA mis-reads strided index tensors
                    gu_q, gu_s, d_q, d_s = (t.index_select(0, e) for t in whole)
                else:
                    gu_q, gu_s, d_q, d_s = self.bank.gather(layer, experts)
                return int4_dequant(gu_q, gu_s, g, h.dtype), int4_dequant(d_q, d_s, g, h.dtype)
            y = grouped_moe(x, idx, wts, dequant, cfg.num_experts, cfg.moe_intermediate_size,
                            cfg.expert_limit(layer), el, self.escale).to(h.dtype)
        if cfg.num_shared_experts:
            y = y + swiglu(x, self.w(p + "shared_experts.gate_proj.weight"), self.w(p + "shared_experts.up_proj.weight"),
                           self.w(p + "shared_experts.down_proj.weight"), cfg.shared_limit(layer))
        return y.view(B, T, D)

    def mla(self, layer: int, h: torch.Tensor, cache: Ling3Cache, positions: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        if h.shape[1] <= 16:                               # decode / short verify: exact reference math
            return super().mla(layer, h, cache, positions)
        from .reference import rope_cos_sin, rope_interleaved
        p = f"model.layers.{layer}.attention."
        B, T, _ = h.shape
        H, dn, dr, dv, r = cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim, \
            cfg.kv_lora_rank
        q = linear(h, self.w(p + "q_proj.weight")).view(B, T, H, dn + dr)
        ckv = linear(h, self.w(p + "kv_a_proj_with_mqa.weight"))
        c = rmsnorm(ckv[..., :r], self.w(p + "kv_a_layernorm.weight"), cfg.rms_norm_eps)
        cos, sin = rope_cos_sin(positions, dr, cfg.rope_theta, h.device)
        q_pe = rope_interleaved(q[..., dn:], cos, sin)
        k_pe = rope_interleaved(ckv[..., r:].unsqueeze(2), cos, sin).squeeze(2)
        st = cache.mla.get(layer)
        c_all = torch.cat([st[0], c], 1) if st is not None else c
        kpe_all = torch.cat([st[1], k_pe], 1) if st is not None else k_pe
        cache.mla[layer] = (c_all, kpe_all)
        S = c_all.shape[1]
        kv = linear(c_all, self.w(p + "kv_b_proj.weight")).view(B, S, H, dn + dv)
        k = torch.cat([kv[..., :dn], kpe_all.unsqueeze(2).expand(B, S, H, dr)], -1).transpose(1, 2)
        v = kv[..., dn:].transpose(1, 2)
        qf = torch.cat([q[..., :dn], q_pe], -1).transpose(1, 2)
        scale = (dn + dr) ** -0.5 * cfg.rope_mscale
        o = causal_attention(qf, k, v, scale).transpose(1, 2)    # [B, T, H, dv]
        gate = torch.sigmoid(linear(h, self.w(p + "g_proj.weight")).float()).to(h.dtype)
        o = o * gate.unsqueeze(-1)
        return linear(o.reshape(B, T, H * dv), self.w(p + "dense.weight"))


# ----------------------------------------------------------------------------------------------- runtime
@dataclass
class SamplingParams:
    temperature: float = 0.6
    top_k: int = 20
    top_p: float = 0.95
    min_p: float = 0.0
    seed: int = -1
    repetition_penalty: float = 1.0


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    reused_tokens: int = 0
    completion_tokens: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    finish_reason: str = "length"

    @property
    def prefill_tps(self) -> float:
        n = self.prompt_tokens - self.reused_tokens
        return n / self.prefill_s if self.prefill_s > 0 else 0.0

    @property
    def decode_tps(self) -> float:
        return self.completion_tokens / self.decode_s if self.decode_s > 0 else 0.0


def sample(logits: torch.Tensor, p: SamplingParams, gen: torch.Generator | None, history=None) -> int:
    """llama.cpp chain: top_k -> top_p -> min_p -> temperature (greedy when temperature <= 0)."""
    x = logits.float().view(-1)
    if p.repetition_penalty != 1.0 and history:
        ids = torch.tensor(sorted(set(history[-256:])), device=x.device)
        v = x[ids]
        x[ids] = torch.where(v > 0, v / p.repetition_penalty, v * p.repetition_penalty)
    if p.temperature <= 0:
        return int(x.argmax())
    k = min(p.top_k if p.top_k > 0 else 256, x.numel())
    vals, idx = torch.topk(x, k)
    probs = torch.softmax(vals, -1)
    if p.top_p < 1.0:
        c = probs.cumsum(-1)
        keep = (c - probs) < p.top_p
        vals, idx = vals[keep], idx[keep]
        probs = torch.softmax(vals, -1)
    if p.min_p > 0:
        keep = probs >= p.min_p * probs[0]
        vals, idx = vals[keep], idx[keep]
    probs = torch.softmax(vals / p.temperature, -1)
    j = torch.multinomial(probs.cpu(), 1, generator=gen)
    return int(idx[int(j)])


class Ling3Runtime:
    def __init__(self, path: str, device: str = "auto", dtype=torch.bfloat16, max_ctx: int = 32768,
                 expert_budget_gib: float | None = None, prefill_chunk: int = 4096, log=print, fast: bool = True,
                 getter: Callable[[str], torch.Tensor] | None = None, cfg: Ling3Config | None = None,
                 adapter: str | dict | None = None):
        self.device = _pick_device(device)
        self.cfg = cfg or Ling3Config.from_pretrained(path)
        self.reader = None if getter else CheckpointReader(path)
        get = getter or self.reader.get
        self.max_ctx, self.prefill_chunk, self.log = max_ctx, prefill_chunk, log
        release = self.reader.release if self.reader is not None else None
        bank = ExpertBank(self.cfg, get, self.device, expert_budget_gib, log, release) if self.cfg.is_int4 else None
        if release is not None:
            release()
        self.model = _Model(self.cfg, get, self.device, dtype, bank, fast=fast)
        self.adapter_info = None
        if adapter is not None:                        # MimiCat LoRA (see deepinfer.ling3.adapter)
            from .adapter import load_adapter
            ad = load_adapter(adapter) if isinstance(adapter, str) else adapter
            self.adapter_info = self.model.load_adapter(ad)
            if log:
                log(f"[ling3] adapter: {self.adapter_info['merged']} always-on targets merged, expert LoRA on "
                    f"{len(self.adapter_info['expert_layers'])} layers")
        self.cache = Ling3Cache()
        self.ids: list[int] = []                   # tokens whose effect is in self.cache
        self.snaps: dict[int, dict] = {}           # position -> KDA states (end of last prompt / last reply)
        self.max_snaps = 6                         # ~70 MiB each for Ling-3.0-flash
        self.sticky: int | None = None             # a checkpoint kept while newer snapshots come and go
        self.last_hidden = None
        # Prefix cache across conversations: the state at the first checkpoint of a request (the end of the
        # system prompt + tool list, ~2.4K tokens for a MimiCode session) is kept in host memory, so a new
        # session or a switch between clients restores it instead of prefilling it again (~90 MiB each).
        self.prefix_cache: OrderedDict[bytes, dict] = OrderedDict()
        self.prefix_cache_max, self.prefix_cache_min = 8, 256

    # ------------------------------------------------------------------------------------------- cache
    def _kda_copy(self, kda: dict) -> dict:
        return {k: tuple(None if t is None else t.clone() for t in v) for k, v in kda.items()}

    def _restore(self, n: int) -> int:
        """Reuse the first ``n`` cached tokens if the KDA state is known there (else the nearest snapshot
        below ``n``); returns how many tokens were kept."""
        if n == len(self.ids):
            return n
        keep = max((p for p in self.snaps if p <= n), default=0)
        if keep == 0:
            self.cache, self.ids, self.snaps = Ling3Cache(), [], {}
            return 0
        self.cache.kda = self._kda_copy(self.snaps[keep])
        self.cache.mla = {k: (c[:, :keep], kp[:, :keep]) for k, (c, kp) in self.cache.mla.items()}
        self.cache.pos = keep
        self.ids = self.ids[:keep]
        self.snaps = {p: s for p, s in self.snaps.items() if p <= keep}
        return keep

    def _achievable(self, n: int) -> int:
        """How many of the first ``n`` cached tokens :meth:`_restore` would keep."""
        return n if n == len(self.ids) else max((p for p in self.snaps if p <= n), default=0)

    def _snapshot(self, sticky: bool = False) -> None:
        pos = len(self.ids)
        self.snaps[pos] = self._kda_copy(self.cache.kda)
        if sticky:
            self.sticky = pos
            self._prefix_store()
        while len(self.snaps) > self.max_snaps:
            del self.snaps[min(p for p in self.snaps if p != self.sticky)]

    @staticmethod
    def _key(ids: Sequence[int]) -> bytes:
        import hashlib
        from array import array
        return hashlib.sha1(array("q", ids).tobytes()).digest()

    def _prefix_store(self) -> None:
        n = len(self.ids)
        if n < self.prefix_cache_min:
            return
        key = self._key(self.ids)
        if key in self.prefix_cache:
            self.prefix_cache.move_to_end(key)
            return
        host = torch.device("cpu")
        self.prefix_cache[key] = {
            "n": n,
            "kda": {k: tuple(None if t is None else t.to(host, copy=True) for t in v) for k, v in self.cache.kda.items()},
            "mla": {k: (c[:, :n].to(host, copy=True), kp[:, :n].to(host, copy=True))
                    for k, (c, kp) in self.cache.mla.items()}}
        while len(self.prefix_cache) > self.prefix_cache_max:
            self.prefix_cache.popitem(last=False)

    def _prefix_restore(self, prompt_ids: Sequence[int], better_than: int) -> int:
        """Restore the longest cached prefix of ``prompt_ids`` longer than ``better_than`` tokens; 0 if none."""
        for key, e in sorted(self.prefix_cache.items(), key=lambda kv: -kv[1]["n"]):
            n = e["n"]
            if not better_than < n < len(prompt_ids) or self._key(prompt_ids[:n]) != key:
                continue
            dev = self.device
            self.cache = Ling3Cache()
            self.cache.kda = {k: tuple(None if t is None else t.to(dev, copy=True) for t in v) for k, v in e["kda"].items()}
            self.cache.mla = {k: (c.to(dev, copy=True), kp.to(dev, copy=True)) for k, (c, kp) in e["mla"].items()}
            self.cache.pos = n
            self.ids = list(prompt_ids[:n])
            self.snaps = {n: self._kda_copy(self.cache.kda)}
            self.sticky = n
            self.prefix_cache.move_to_end(key)
            return n
        return 0

    def _feed(self, ids: Sequence[int], checkpoints: Sequence[int] = ()) -> torch.Tensor:
        """Run tokens through the model, return fp32 logits of the last position.

        ``checkpoints`` are absolute positions inside this feed where the KDA states are snapshotted, so a
        later prompt that shares only that much prefix still reuses it (the first one is kept the longest)."""
        base = len(self.ids)
        cuts = sorted({c - base for c in checkpoints if base < c < base + len(ids)})
        first = min(checkpoints) if checkpoints else None
        hn = None
        start = 0
        for end in cuts + [len(ids)]:
            for s in range(start, end, self.prefill_chunk):
                chunk = torch.tensor([list(ids[s:min(s + self.prefill_chunk, end)])], device=self.device)
                hn = self.model.run_layers(chunk, self.cache)
            self.ids += list(ids[start:end])
            if end < len(ids):
                self._snapshot(sticky=base + end == first)
            start = end
        self.last_hidden = hn[:, -1:]
        return self.model.head(hn[0, -1])

    # ------------------------------------------------------------------------------------------- generate
    @torch.no_grad()
    def generate(self, prompt_ids: Sequence[int], params: SamplingParams, *, max_new_tokens: int = 256,
                 stop_ids: Sequence[int] = (), on_token: Callable[[int], bool | None] | None = None,
                 speculative: bool = True, checkpoints: Sequence[int] = ()) -> tuple[list[int], GenerationStats]:
        """``checkpoints``: prompt positions to snapshot during prefill (see :meth:`_feed`)."""
        st = GenerationStats(prompt_tokens=len(prompt_ids))
        gen = torch.Generator().manual_seed(params.seed if params.seed >= 0 else time.time_ns() & 0x7FFFFFFF)
        common = 0
        for a, b in zip(self.ids, prompt_ids):
            if a != b:
                break
            common += 1
        if common == len(prompt_ids):               # identical prompt: recompute the last token for its logits
            common -= 1
        st.reused_tokens = self._prefix_restore(prompt_ids, self._achievable(common)) or self._restore(common)
        t0 = time.perf_counter()
        logits = self._feed(prompt_ids[st.reused_tokens:], checkpoints)
        self._snapshot()
        _sync(self.device)
        st.prefill_s = time.perf_counter() - t0
        stop = set(int(t) for t in stop_ids)
        out: list[int] = []
        t1 = time.perf_counter()
        budget = min(max_new_tokens, self.max_ctx - len(prompt_ids) - 1)
        while len(out) < budget:
            tok = sample(logits, params, gen, list(prompt_ids) + out)
            if tok in stop:
                st.finish_reason = "stop"
                break
            out.append(tok)
            if on_token is not None and on_token(tok) is False:
                st.finish_reason = "stop"
                break
            logits = self._feed([tok])
        _sync(self.device)
        st.decode_s = time.perf_counter() - t1
        st.completion_tokens = len(out)
        self._snapshot()
        return out, st


def _pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    try:
        import torch_musa  # noqa: F401
        if torch.musa.is_available():
            return torch.device("musa")
    except Exception:  # noqa: BLE001
        pass
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "musa":
        torch.musa.synchronize()
