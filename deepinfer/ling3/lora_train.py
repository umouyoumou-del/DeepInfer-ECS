"""Streaming LoRA fine-tuning of Ling-3.0 on a single accelerator (the MimiCat V1 trainer core).

Memory model (124B total parameters, one 48 GB card):

* frozen non-expert weights (BF16, ~7 GB) stay on the device;
* frozen routed experts stay int4 (compressed-tensors layout) in host memory and are streamed in one MoE layer
  at a time (``ExpertStore``), then dequantised on the device;
* LoRA on attention / KDA projections, shared experts, dense MLPs and the MTP layer lives on the device;
* per-expert LoRA (``expert_rank``) and its AdamW state live in host memory and are streamed with the layer; the
  update of a layer's expert LoRA runs as soon as that layer's backward is done ("streaming training").

Activation memory is bounded by explicit per-layer checkpointing: the forward pass keeps only each layer's input;
the backward pass re-runs one layer with autograd, back-propagates, updates that layer's streamed state and moves
on.  Packed batches carry document boundaries; KDA state, short-conv state and RoPE positions restart at each
document and attention never crosses one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from .attn import causal_attention
from .config import Ling3Config
from .kda import gated_rmsnorm, kda_chunk, kda_gate, l2norm, short_conv
from .moe import grouped_moe
from .reference import rmsnorm, rope_cos_sin, rope_interleaved, route


@dataclass
class LoRAConfig:
    rank: int = 64
    alpha: float = 64.0
    expert_rank: int = 8              # 0 disables routed-expert LoRA
    expert_alpha: float = 16.0
    lr: float = 1e-4
    expert_lr: float = 1e-4
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    mtp_weight: float = 0.3           # 0 disables MTP training
    train_mtp: bool = True
    ce_chunk: int = 2048              # tokens per chunk of the LM-head cross-entropy
    kda_chunk: int = 16
    first_trained_layer: int = 0      # layers below this get no LoRA and no backward pass
    loop_start: int = 0               # inclusive start layer of Sandwich Loop Core (e.g. 14 on 42L)
    loop_end: int = 0                 # exclusive end layer of Sandwich Loop Core (e.g. 28 on 42L)
    loop_max_r: int = 1               # total passes through Core (1 = disabled, 2..4 = Loop)
    loop_halt_threshold: float = 0.85 # adaptive early-exit threshold (paired with init.ae ctrl_should_halt)
    halt_loss_weight: float = 0.1     # BCE weight for halt_gate when doc_target_loops is provided

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    @property
    def expert_scale(self) -> float:
        return self.expert_alpha / max(self.expert_rank, 1)


# ------------------------------------------------------------------------------------------------------- targets
def lora_targets(cfg: Ling3Config, layer: int) -> dict[str, tuple[int, int]]:
    """Name (relative to ``model.layers.{layer}.``) -> (out, in) of every always-on LoRA target in a layer."""
    D, H = cfg.hidden_size, cfg.num_attention_heads
    t: dict[str, tuple[int, int]] = {}
    if cfg.is_mla(layer):
        t["attention.q_proj"] = (H * cfg.qk_head_dim, D)
        t["attention.kv_a_proj_with_mqa"] = (cfg.kv_lora_rank + cfg.qk_rope_head_dim, D)
        t["attention.kv_b_proj"] = (H * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank)
        t["attention.dense"] = (D, H * cfg.v_head_dim)
    else:
        P = H * cfg.head_dim
        for n in ("q_proj", "k_proj", "v_proj", "g_proj"):
            t[f"attention.{n}"] = (P, D)
        t["attention.o_proj"] = (D, P)
    if cfg.is_moe(layer):
        S = cfg.moe_shared_expert_intermediate_size * cfg.num_shared_experts
        if S:
            t["mlp.shared_experts.gate_proj"] = (S, D)
            t["mlp.shared_experts.up_proj"] = (S, D)
            t["mlp.shared_experts.down_proj"] = (D, S)
    else:
        t["mlp.gate_proj"] = (cfg.intermediate_size, D)
        t["mlp.up_proj"] = (cfg.intermediate_size, D)
        t["mlp.down_proj"] = (D, cfg.intermediate_size)
    if layer >= cfg.num_hidden_layers:
        t["eh_proj"] = (D, 2 * D)
    return t


def init_lora(out_f: int, in_f: int, rank: int, device, gen: torch.Generator | None = None, std_b: float = 0.0):
    """Kaiming-uniform A, zero B (the usual LoRA init; ``std_b`` > 0 only for tests)."""
    a = torch.empty(rank, in_f, device="cpu", dtype=torch.float32)
    bound = 1.0 / math.sqrt(in_f)
    a.uniform_(-bound, bound, generator=gen)
    b = torch.randn(out_f, rank, generator=gen) * std_b if std_b else torch.zeros(out_f, rank)
    return a.to(device).requires_grad_(True), b.to(device).requires_grad_(True)


def lora_linear(x: torch.Tensor, w: torch.Tensor, ab, scale: float) -> torch.Tensor:
    y = F.linear(x, w.to(x.dtype))
    if ab is not None:
        a, b = ab
        y = y + F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype)) * scale
    return y


# ------------------------------------------------------------------------------------------------------- experts
class ExpertStore:
    """Routed-expert weights of every MoE layer, int4 in (pinned) host memory, streamed to the device per layer.

    ``load(get, cfg)`` builds per-layer stacked tensors from compressed-tensors names; ``fetch(layer)`` returns
    device tensors ``(gate_up_q [E, 2F, D/8] int32, gate_up_s [E, 2F, D/g], down_q [E, D, F/8], down_s [E, D, F/g])``.
    A layer may be pinned resident on the device (``resident``) to trade VRAM for PCIe traffic.
    """

    def __init__(self, cfg: Ling3Config, device, pin: bool = True):
        self.cfg, self.device, self.pin = cfg, torch.device(device), pin
        self.host: dict[int, tuple[torch.Tensor, ...]] = {}
        self.resident: dict[int, tuple[torch.Tensor, ...]] = {}
        self.subset_ids: dict[int, torch.Tensor] = {}   # layer -> global expert ids [K] on device

    def add_layer(self, layer: int, get: Callable[[str], torch.Tensor], subset: list[int] | None = None):
        cfg = self.cfg
        p = f"model.layers.{layer}.mlp.experts."
        e_ids = list(range(cfg.num_experts)) if subset is None else [int(e) for e in subset]
        gu_q, gu_s, d_q, d_s = [], [], [], []
        for e in e_ids:
            gu_q.append(torch.cat([get(p + f"{e}.gate_proj.weight_packed"), get(p + f"{e}.up_proj.weight_packed")]))
            gu_s.append(torch.cat([get(p + f"{e}.gate_proj.weight_scale"), get(p + f"{e}.up_proj.weight_scale")]))
            d_q.append(get(p + f"{e}.down_proj.weight_packed"))
            d_s.append(get(p + f"{e}.down_proj.weight_scale"))
        ts = tuple(torch.stack(x).contiguous() for x in (gu_q, gu_s, d_q, d_s))
        if self.pin and self.device.type != "cpu":
            ts = tuple(t.pin_memory() for t in ts)
        self.host[layer] = ts
        if subset is not None:
            self.subset_ids[layer] = torch.tensor(e_ids, dtype=torch.long, device=self.device)

    def make_resident(self, layer: int):
        self.resident[layer] = tuple(t.to(self.device, non_blocking=True) for t in self.host[layer])

    def fetch(self, layer: int):
        if layer in self.resident:
            return self.resident[layer]
        return tuple(t.to(self.device, non_blocking=True) for t in self.host[layer])

    def dequant(self, layer: int, dtype=torch.bfloat16, experts: torch.Tensor | None = None):
        """Dequantise the layer's experts (or just ``experts``) to ``dtype`` on the device.

        A whole layer is 1.4 GiB of packed int4, so when only a group of experts is wanted the selection
        happens on the host and only that group crosses PCIe."""
        from .runtime import int4_dequant              # Triton on CUDA / MUSA, torch elsewhere
        g = self.cfg.int4_group_size
        if layer in self.resident:
            ts = self.resident[layer]
            if experts is not None:
                ts = tuple(t.index_select(0, experts) for t in ts)
        elif experts is not None:
            idx = experts.to("cpu")
            ts = tuple(t.index_select(0, idx).to(self.device, non_blocking=False) for t in self.host[layer])
        else:
            ts = self.fetch(layer)
        return int4_dequant(ts[0], ts[1], g, dtype), int4_dequant(ts[2], ts[3], g, dtype)


class ExpertLoRA:
    """Per-expert LoRA of one MoE layer with AdamW state, kept in host memory between uses."""

    NAMES = ("ag", "bg", "au", "bu", "ad", "bd")

    def __init__(self, cfg: Ling3Config, r: int, device, gen: torch.Generator | None = None, std_b: float = 0.0):
        E, D, Fi = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        shapes = {"ag": (E, r, D), "bg": (E, Fi, r), "au": (E, r, D), "bu": (E, Fi, r),
                  "ad": (E, r, Fi), "bd": (E, D, r)}
        self.p, self.m, self.v = {}, {}, {}
        for n, s in shapes.items():
            if n.startswith("a"):
                fan_in = s[-1]
                t = torch.empty(s).uniform_(-1 / math.sqrt(fan_in), 1 / math.sqrt(fan_in), generator=gen)
            else:
                t = torch.randn(s, generator=gen) * std_b if std_b else torch.zeros(s)
            self.p[n], self.m[n], self.v[n] = t, torch.zeros(s), torch.zeros(s)
        self.grad: dict[str, torch.Tensor] | None = None
        self.step = 0
        self.device = torch.device(device)
        if self.device.type != "cpu":
            for d in (self.p, self.m, self.v):
                for n in d:
                    d[n] = d[n].pin_memory()

    def to_device(self, requires_grad: bool):
        """Fresh device copies (never aliases of the host masters, so the in-place update stays legal)."""
        return {n: self.p[n].to(self.device, non_blocking=True, copy=True).requires_grad_(requires_grad)
                for n in self.NAMES}

    def accumulate(self, dev_params: dict[str, torch.Tensor]):
        g = {n: dev_params[n].grad.detach().to("cpu", torch.float32) for n in self.NAMES}
        if self.grad is None:
            self.grad = g
        else:
            for n in self.NAMES:
                self.grad[n] += g[n]

    def adamw(self, lr: float, betas, eps: float, wd: float, grad_scale: float = 1.0):
        if self.grad is None:
            return
        self.step += 1
        from deepinfer.moe import aura_backend
        use_aura = aura_backend.has_ling3_int4()
        b1, b2 = betas
        c1, c2 = 1 - b1 ** self.step, 1 - b2 ** self.step
        for n in self.NAMES:
            if use_aura and aura_backend.adamw_step_f32(
                self.p[n], self.grad[n], self.m[n], self.v[n],
                lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd,
                step=self.step, grad_scale=grad_scale,
            ):
                continue
            g = self.grad[n] * grad_scale
            self.m[n].mul_(b1).add_(g, alpha=1 - b1)
            self.v[n].mul_(b2).addcmul_(g, g, value=1 - b2)
            if wd:
                self.p[n].mul_(1 - lr * wd)
            self.p[n].addcdiv_(self.m[n] / c1, (self.v[n] / c2).sqrt_().add_(eps), value=-lr)
        self.grad = None


# ------------------------------------------------------------------------------------------------------- model
class Ling3LoRATrainer:
    """Forward / backward / update for packed batches.  ``get(name)`` returns frozen non-expert tensors."""

    def __init__(self, cfg: Ling3Config, get: Callable[[str], torch.Tensor], experts: ExpertStore, lcfg: LoRAConfig,
                 device="cpu", dtype=torch.bfloat16, seed: int = 0, kda_fn: Callable | None = None,
                 test_std_b: float = 0.0):
        self.cfg, self.lcfg, self.device, self.dtype = cfg, lcfg, torch.device(device), dtype
        self.experts = experts
        self._get = get
        self._w: dict[str, torch.Tensor] = {}
        self.kda_fn = kda_fn or (lambda q, k, v, g, b, s: kda_chunk(q, k, v, g, b, state=s, chunk=lcfg.kda_chunk))
        self.kda_varlen = bool(getattr(kda_fn, "varlen", False))
        gen = torch.Generator().manual_seed(seed)
        self.n_layers = cfg.num_hidden_layers + (cfg.num_nextn_predict_layers if lcfg.train_mtp else 0)
        self.first = max(0, int(lcfg.first_trained_layer))
        self.lora: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for i in range(self.n_layers):
            if i < self.first:
                continue
            for name, (o, n) in lora_targets(cfg, i).items():
                self.lora[f"model.layers.{i}.{name}"] = init_lora(o, n, lcfg.rank, self.device, gen, test_std_b)
        self.expert_lora: dict[int, ExpertLoRA] = {}
        if lcfg.expert_rank:
            for i in range(self.first, self.n_layers):
                if cfg.is_moe(i):
                    self.expert_lora[i] = ExpertLoRA(cfg, lcfg.expert_rank, self.device, gen, test_std_b)
        self.loop_enabled = (
            lcfg.loop_max_r > 1
            and 0 <= lcfg.loop_start < lcfg.loop_end <= cfg.num_hidden_layers
        )
        self.loop_params: dict[str, torch.Tensor] = {}
        if self.loop_enabled:
            extra_r = lcfg.loop_max_r - 1
            init_alpha = float(test_std_b) if test_std_b else 0.0
            self.loop_params["alpha"] = torch.full(
                (extra_r,), init_alpha, device=self.device, dtype=torch.float32
            ).requires_grad_(True)
            self.loop_params["step_embed"] = torch.zeros(
                (extra_r, cfg.hidden_size), device=self.device, dtype=torch.float32
            ).requires_grad_(True)
            self.loop_params["halt_w"] = torch.zeros(
                (1, cfg.hidden_size), device=self.device, dtype=torch.float32
            ).requires_grad_(True)
            self.loop_params["halt_b"] = torch.zeros(
                (1,), device=self.device, dtype=torch.float32
            ).requires_grad_(True)
        params = [t for ab in self.lora.values() for t in ab] + list(self.loop_params.values())
        self.opt = torch.optim.AdamW(params, lr=lcfg.lr, betas=lcfg.betas, eps=lcfg.eps,
                                     weight_decay=lcfg.weight_decay)

    # -------------------------------------------------------------------------------------------- weights
    def w(self, name: str) -> torch.Tensor:
        t = self._w.get(name)
        if t is None:
            t = self._get(name).to(self.device)
            if t.is_floating_point() and t.dtype != torch.float32:
                t = t.to(self.dtype)
            self._w[name] = t
        return t

    def lin(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return lora_linear(x, self.w(name + ".weight"), self.lora.get(name), self.lcfg.scale)

    # -------------------------------------------------------------------------------------------- blocks
    def _mla(self, i: int, h: torch.Tensor, docs: list[tuple[int, int]], pos: torch.Tensor) -> torch.Tensor:
        cfg, p = self.cfg, f"model.layers.{i}.attention."
        T = h.shape[0]
        H, dn, dr, dv, r = cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim, \
            cfg.kv_lora_rank
        q = self.lin(h, p + "q_proj").view(T, H, dn + dr)
        ckv = self.lin(h, p + "kv_a_proj_with_mqa")
        c = rmsnorm(ckv[:, :r], self.w(p + "kv_a_layernorm.weight"), cfg.rms_norm_eps)
        cos, sin = rope_cos_sin(pos, dr, cfg.rope_theta, h.device)
        q_pe = rope_interleaved(q[:, :, dn:].unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0)).squeeze(0)
        k_pe = rope_interleaved(ckv[:, r:].view(1, T, 1, dr), cos.unsqueeze(0), sin.unsqueeze(0)).view(T, dr)
        kv = self.lin(c, p + "kv_b_proj").view(T, H, dn + dv)
        qf = torch.cat([q[:, :, :dn], q_pe], -1)
        kf = torch.cat([kv[:, :, :dn], k_pe.unsqueeze(1).expand(T, H, dr)], -1)
        vf = kv[:, :, dn:]
        scale = (dn + dr) ** -0.5 * cfg.rope_mscale
        outs = []
        for s, e in docs:                                            # attention never crosses documents
            qq, kk, vv = (x[s:e].transpose(0, 1) for x in (qf, kf, vf))
            o = causal_attention(qq.unsqueeze(0), kk.unsqueeze(0), vv.unsqueeze(0), scale)
            outs.append(o.squeeze(0).transpose(0, 1))
        o = torch.cat(outs, 0)
        gate = torch.sigmoid(F.linear(h, self.w(p + "g_proj.weight")).float()).to(h.dtype)
        o = o * gate.unsqueeze(-1)
        return self.lin(o.reshape(T, H * dv), p + "dense")

    def _kda(self, i: int, h: torch.Tensor, docs: list[tuple[int, int]]) -> torch.Tensor:
        cfg, p = self.cfg, f"model.layers.{i}.attention."
        T = h.shape[0]
        H, D = cfg.num_attention_heads, cfg.head_dim
        qp, kp, vp = self.lin(h, p + "q_proj"), self.lin(h, p + "k_proj"), self.lin(h, p + "v_proj")
        f = F.linear(h, self.w(p + "f_proj.weight")).view(T, H, D)
        braw = F.linear(h, self.w(p + "b_proj.weight"))
        A_log, dt = self.w(p + "A_log"), self.w(p + "dt_bias")
        # The short convolutions must not see across document boundaries, so they run per document (muDNN,
        # no per-shape compilation).  The recurrence itself is one varlen call over the packed batch: its
        # shape is then the same every step, which matters because the Triton kernels autotune per shape.
        qs, ks, vs = [], [], []
        for s, e in docs:
            qs.append(short_conv(qp[s:e].unsqueeze(0), self.w(p + "q_conv1d.weight"))[0])
            ks.append(short_conv(kp[s:e].unsqueeze(0), self.w(p + "k_conv1d.weight"))[0])
            vs.append(short_conv(vp[s:e].unsqueeze(0), self.w(p + "v_conv1d.weight"))[0])
        q = torch.cat(qs, 1).view(1, T, H, D)
        k = torch.cat(ks, 1).view(1, T, H, D)
        v = torch.cat(vs, 1).view(1, T, H, D)
        g = kda_gate(f.unsqueeze(0), A_log, dt, cfg.kda_lower_bound_effective)
        beta = torch.sigmoid(braw.float()).unsqueeze(0)
        if self.kda_varlen:
            cu = torch.tensor([0] + [e for _, e in docs], dtype=torch.int32, device=h.device)
            o, _ = self.kda_fn(l2norm(q), l2norm(k), v.float(), g, beta, None, cu)
            o = o.squeeze(0)
        else:
            outs = []
            for s, e in docs:
                oi, _ = self.kda_fn(l2norm(q[:, s:e]), l2norm(k[:, s:e]), v[:, s:e].float(), g[:, s:e],
                                    beta[:, s:e], None)
                outs.append(oi.squeeze(0))
            o = torch.cat(outs, 0)
        o = o.to(h.dtype)
        gte = self.lin(h, p + "g_proj").view(T, H, D)
        o = gated_rmsnorm(o, gte, self.w(p + "o_norm.weight"), cfg.rms_norm_eps).to(h.dtype)
        return self.lin(o.reshape(T, H * D), p + "o_proj")

    def _swiglu(self, x, prefix: str, limit):
        g = F.silu(self.lin(x, prefix + "gate_proj").float())
        u = self.lin(x, prefix + "up_proj").float()
        if limit is not None:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        return self.lin((g * u).to(x.dtype), prefix + "down_proj")

    def _moe(self, i: int, h: torch.Tensor, elora: dict | None) -> torch.Tensor:
        cfg, p = self.cfg, f"model.layers.{i}.mlp."
        sub = self.experts.subset_ids.get(i)
        if sub is not None:
            # Restricted-expert routing (matches fast30 active subset, fits in 19 GiB RAM + 15 GiB A2)
            gw = self.w(p + "gate.weight").index_select(0, sub)
            gb = self.w(p + "gate.expert_bias").index_select(0, sub)
            scores = torch.sigmoid(F.linear(h.float(), gw.float()))
            sel = scores + gb.float()
            k_eff = min(cfg.num_experts_per_tok, int(sub.numel()))
            idx = sel.topk(k_eff, dim=-1).indices
            wts = scores.gather(-1, idx)
            if cfg.norm_topk_prob:
                wts = wts / (wts.sum(-1, keepdim=True) + 1e-20)
            wts = wts * cfg.routed_scaling_factor
            num_e = int(sub.numel())
        else:
            idx, wts = route(h, self.w(p + "gate.weight"), self.w(p + "gate.expert_bias"), cfg)
            num_e = cfg.num_experts
        used_aura = False
        if i not in self.experts.resident and elora is None and i in self.experts.host:
            from deepinfer.moe import aura_backend
            if aura_backend.has_ling3_int4():
                gu_q, gu_s, d_q, d_s = self.experts.host[i]
                if torch.is_grad_enabled() and (h.requires_grad or wts.requires_grad):
                    out = aura_backend.ling3_int4_moe_autograd(
                        h, idx, wts, gu_q, gu_s, d_q, d_s,
                        group_size=cfg.int4_group_size, swiglu_limit=cfg.expert_limit(i),
                    ).to(h.dtype)
                else:
                    out = aura_backend.ling3_int4_moe(
                        h, gu_q, gu_s, d_q, d_s, idx, wts,
                        group_size=cfg.int4_group_size, swiglu_limit=cfg.expert_limit(i),
                    ).to(h.dtype)
                used_aura = True
        if not used_aura:
            w_gu, w_d = self.experts.dequant(i, h.dtype)
            out = grouped_moe(h, idx, wts, lambda e: (w_gu.index_select(0, e), w_d.index_select(0, e)),
                              num_e, cfg.moe_intermediate_size, cfg.expert_limit(i), elora,
                              self.lcfg.expert_scale).to(h.dtype)
        if cfg.num_shared_experts:
            out = out + self._swiglu(h, p + "shared_experts.", cfg.shared_limit(i))
        return out

    def layer(self, i: int, x: torch.Tensor, docs, pos, elora=None) -> torch.Tensor:
        cfg, p = self.cfg, f"model.layers.{i}."
        h = rmsnorm(x, self.w(p + "input_layernorm.weight"), cfg.rms_norm_eps)
        x = x + (self._mla(i, h, docs, pos) if cfg.is_mla(i) else self._kda(i, h, docs))
        h = rmsnorm(x, self.w(p + "post_attention_layernorm.weight"), cfg.rms_norm_eps)
        x = x + (self._moe(i, h, elora) if cfg.is_moe(i) else self._swiglu(h, p + "mlp.", None))
        return x

    # -------------------------------------------------------------------------------------------- losses
    def _ce_chunks(self, hn: torch.Tensor, targets: torch.Tensor, denom: float) -> torch.Tensor:
        """Sum of token CE / denom over positions with targets != -100, computed in chunks (differentiable)."""
        sel = (targets != -100).nonzero(as_tuple=True)[0].contiguous()
        total = hn.new_zeros((), dtype=torch.float32)
        W = self.w("lm_head.weight")
        for s in range(0, sel.numel(), self.lcfg.ce_chunk):
            ix = sel[s:s + self.lcfg.ce_chunk]
            logits = F.linear(hn[ix], W).float()
            total = total + F.cross_entropy(logits, targets[ix], reduction="sum") / denom
        return total

    def _ce_grad(self, hn: torch.Tensor, targets: torch.Tensor, denom: float) -> tuple[float, torch.Tensor]:
        """Chunked CE with the gradient w.r.t. ``hn`` taken chunk by chunk: only one chunk of logits
        (chunk x vocab fp32) is alive at a time.  Returns (summed loss / denom, d loss / d hn)."""
        sel = (targets != -100).nonzero(as_tuple=True)[0].contiguous()
        W = self.w("lm_head.weight")
        grad = torch.zeros_like(hn, dtype=torch.float32)
        total = 0.0
        for s in range(0, sel.numel(), self.lcfg.ce_chunk):
            ix = sel[s:s + self.lcfg.ce_chunk]
            hc = hn[ix].detach().requires_grad_(True)
            loss = F.cross_entropy(F.linear(hc, W).float(), targets[ix], reduction="sum") / denom
            (g,) = torch.autograd.grad(loss, hc)
            grad[ix] = g.float()
            total += float(loss.detach())
        return total, grad.to(hn.dtype)

    @staticmethod
    def shifted_targets(labels: torch.Tensor, docs, k: int) -> torch.Tensor:
        """targets[t] = labels[t + k] inside a document, -100 where t + k leaves it."""
        tgt = torch.full_like(labels, -100)
        for s, e in docs:
            if e - s > k:
                tgt[s:e - k] = labels[s + k:e]
        return tgt

    # -------------------------------------------------------------------------------------------- step
    def positions(self, docs, T: int) -> torch.Tensor:
        pos = torch.empty(T, dtype=torch.long)
        for s, e in docs:
            pos[s:e] = torch.arange(e - s)
        return pos.to(self.device)

    def forward_backward(self, ids: torch.Tensor, labels: torch.Tensor, docs: list[tuple[int, int]],
                         loss_denom: float | None = None,
                         doc_target_loops: list[int] | None = None) -> dict:
        """One packed micro-batch: accumulate LoRA grads; returns {'loss', 'mtp_loss', 'tokens'}."""
        cfg, lc = self.cfg, self.lcfg
        ids, labels = ids.to(self.device), labels.to(self.device)
        T = ids.shape[0]
        pos = self.positions(docs, T)
        tgt = self.shifted_targets(labels, docs, 1)
        n_tok = int((tgt != -100).sum())
        denom = float(loss_denom or max(n_tok, 1))
        L = cfg.num_hidden_layers
        # ---- forward without graphs, keep layer inputs (supports Zero-Init Sandwich Loop)
        has_tloops = (
            self.loop_enabled
            and doc_target_loops is not None
            and len(doc_target_loops) == len(docs)
        )
        pass_masks: list[torch.Tensor] = []
        halt_targets: torch.Tensor | None = None
        if has_tloops:
            halt_targets = torch.zeros(T, dtype=torch.float32, device=self.device)
            for r in range(lc.loop_max_r - 1):
                pm = torch.ones((T, 1), dtype=torch.float32, device=self.device)
                for (s_doc, e_doc), tl in zip(docs, doc_target_loops):
                    if int(tl) <= 1 and r == 0:
                        halt_targets[s_doc:e_doc] = 1.0
                    if int(tl) < r + 2:
                        pm[s_doc:e_doc, 0] = 0.0
                pass_masks.append(pm)

        saved: list = [None] * L
        loop_saved: list[tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]] = []
        x_halt_in: torch.Tensor | None = None
        with torch.no_grad():
            x = F.embedding(ids, self.w("model.word_embeddings.weight"))
            for i in range(L):
                if i >= self.first:                    # only trained layers are re-run in the backward sweep
                    saved[i] = x
                el = self.expert_lora[i].to_device(False) if i in self.expert_lora else None
                x = self.layer(i, x, docs, pos, el)
                if self.loop_enabled and i == lc.loop_end - 1:
                    x_halt_in = x.detach()
                    for r in range(lc.loop_max_r - 1):
                        x_base = x
                        step_e = self.loop_params["step_embed"][r].to(x.dtype)
                        x_cur = x_base + step_e
                        core_ins: list[torch.Tensor] = []
                        for ci in range(lc.loop_start, lc.loop_end):
                            core_ins.append(x_cur)
                            cel = self.expert_lora[ci].to_device(False) if ci in self.expert_lora else None
                            x_cur = self.layer(ci, x_cur, docs, pos, cel)
                        y_core = x_cur
                        gate = torch.tanh(self.loop_params["alpha"][r]).to(x.dtype)
                        if has_tloops:
                            gate = gate * pass_masks[r].to(x.dtype)
                        x = x_base + gate * (y_core - x_base)
                        loop_saved.append((x_base, core_ins, y_core))
        # ---- heads (with graph from the last hidden state)
        xl = x.detach().requires_grad_(True)
        hn = rmsnorm(xl, self.w("model.norm.weight"), cfg.rms_norm_eps)
        loss, d_hn = self._ce_grad(hn, tgt, denom)
        mtp_loss = 0.0
        if lc.train_mtp and lc.mtp_weight and cfg.num_nextn_predict_layers:
            mtgt = self.shifted_targets(labels, docs, 2)
            m_den = float(max(int((mtgt != -100).sum()), 1)) if loss_denom is None else denom
            nxt = torch.cat([ids[1:], ids[:1]])                      # token t+1 (garbage at doc ends: no target)
            p = f"model.layers.{L}."
            e = rmsnorm(F.embedding(nxt, self.w("model.word_embeddings.weight")), self.w(p + "enorm.weight"),
                        cfg.rms_norm_eps)
            hh = rmsnorm(hn.detach(), self.w(p + "hnorm.weight"), cfg.rms_norm_eps)   # MTP does not train the trunk
            mx = self.lin(torch.cat([e, hh], -1), p + "eh_proj")
            el = self.expert_lora[L].to_device(True) if L in self.expert_lora else None
            mx = self.layer(L, mx, docs, pos, el)
            mh = rmsnorm(mx, self.w(p + "final_layernorm.weight"), cfg.rms_norm_eps)
            mtp_loss, d_mh = self._ce_grad(mh, mtgt, m_den)
            torch.autograd.backward([hn, mh], [d_hn, d_mh * lc.mtp_weight])
            if el is not None:
                self.expert_lora[L].accumulate(el)
        else:
            hn.backward(d_hn)
        dx = xl.grad
        halt_loss_val = 0.0
        # ---- backward layer by layer (re-run one layer with autograd)
        for i in reversed(range(self.first, L)):
            if self.loop_enabled and i == lc.loop_end - 1:
                if has_tloops and x_halt_in is not None and halt_targets is not None and lc.halt_loss_weight > 0.0:
                    h_logits = F.linear(
                        x_halt_in.float(), self.loop_params["halt_w"], self.loop_params["halt_b"]
                    ).squeeze(-1)
                    h_bce = F.binary_cross_entropy_with_logits(h_logits, halt_targets, reduction="mean")
                    (h_bce * lc.halt_loss_weight).backward()
                    halt_loss_val = float(h_bce.detach().item())
                for r in reversed(range(lc.loop_max_r - 1)):
                    x_base, core_ins, y_core = loop_saved[r]
                    # Compute exact gradients through x = x_base + mask * tanh(alpha[r]) * (y_core - x_base)
                    alpha_param = self.loop_params["alpha"]
                    g_val = torch.tanh(alpha_param[r])
                    pm_f = pass_masks[r] if has_tloops else None
                    diff = (y_core - x_base).float()
                    if pm_f is not None:
                        d_gate = (dx.float() * diff * pm_f).sum()
                        eff_g = (g_val * pm_f).to(dx.dtype)
                        any_active = bool((pm_f > 0).any().item())
                    else:
                        d_gate = (dx.float() * diff).sum()
                        eff_g = g_val.to(dx.dtype)
                        any_active = True
                    d_alpha = d_gate * (1.0 - g_val * g_val)
                    if alpha_param.grad is None:
                        alpha_param.grad = torch.zeros_like(alpha_param)
                    alpha_param.grad[r].add_(d_alpha.detach())
                    dx_base = dx * (1.0 - eff_g)
                    dx_core = dx * eff_g
                    # Backprop through looped Core layers only when gate is non-zero
                    if any_active and float(g_val.abs().item()) > 0.0:
                        for offset, ci in reversed(list(enumerate(range(lc.loop_start, lc.loop_end)))):
                            cxin = core_ins[offset].detach().requires_grad_(True)
                            cel = self.expert_lora[ci].to_device(True) if ci in self.expert_lora else None
                            cy = self.layer(ci, cxin, docs, pos, cel)
                            cy.backward(dx_core)
                            if cel is not None:
                                self.expert_lora[ci].accumulate(cel)
                            dx_core = cxin.grad
                        # Accumulate step_embed[r] gradient and residual gradient into x_base
                        se = self.loop_params["step_embed"]
                        if se.grad is None:
                            se.grad = torch.zeros_like(se)
                        se.grad[r].add_(dx_core.float().sum(dim=0))
                        dx = dx_base + dx_core
                    else:
                        dx = dx_base
                loop_saved.clear()
            need_input_grad = i > self.first
            xin = saved[i].detach().requires_grad_(need_input_grad)
            el = self.expert_lora[i].to_device(True) if i in self.expert_lora else None
            y = self.layer(i, xin, docs, pos, el)
            y.backward(dx)
            if el is not None:
                self.expert_lora[i].accumulate(el)
            dx = xin.grad if need_input_grad else None
            saved[i] = None
        out_metrics = {"loss": loss, "mtp_loss": mtp_loss, "tokens": n_tok}
        if self.loop_enabled:
            out_metrics["loop_alpha"] = [float(v) for v in self.loop_params["alpha"].detach().cpu().tolist()]
            out_metrics["halt_loss"] = halt_loss_val
        return out_metrics

    @torch.no_grad()
    def eval_loss(self, ids: torch.Tensor, labels: torch.Tensor, docs: list[tuple[int, int]]) -> dict:
        """Forward only: summed CE and target counts (main head and MTP head)."""
        cfg = self.cfg
        ids, labels = ids.to(self.device), labels.to(self.device)
        T = ids.shape[0]
        pos = self.positions(docs, T)
        x = F.embedding(ids, self.w("model.word_embeddings.weight"))
        L = cfg.num_hidden_layers
        for i in range(L):
            el = self.expert_lora[i].to_device(False) if i in self.expert_lora else None
            x = self.layer(i, x, docs, pos, el)
            if self.loop_enabled and i == self.lcfg.loop_end - 1:
                for r in range(self.lcfg.loop_max_r - 1):
                    x_base = x
                    x_cur = x_base + self.loop_params["step_embed"][r].to(x.dtype)
                    for ci in range(self.lcfg.loop_start, self.lcfg.loop_end):
                        cel = self.expert_lora[ci].to_device(False) if ci in self.expert_lora else None
                        x_cur = self.layer(ci, x_cur, docs, pos, cel)
                    gate = torch.tanh(self.loop_params["alpha"][r]).to(x.dtype)
                    x = x_base + gate * (x_cur - x_base)
        hn = rmsnorm(x, self.w("model.norm.weight"), cfg.rms_norm_eps)
        tgt = self.shifted_targets(labels, docs, 1)
        out = {"ce_sum": float(self._ce_chunks(hn, tgt, 1.0)), "tokens": int((tgt != -100).sum())}
        if self.lcfg.train_mtp and cfg.num_nextn_predict_layers:
            mtgt = self.shifted_targets(labels, docs, 2)
            p = f"model.layers.{L}."
            nxt = torch.cat([ids[1:], ids[:1]])
            e = rmsnorm(F.embedding(nxt, self.w("model.word_embeddings.weight")), self.w(p + "enorm.weight"),
                        cfg.rms_norm_eps)
            hh = rmsnorm(hn, self.w(p + "hnorm.weight"), cfg.rms_norm_eps)
            mx = self.lin(torch.cat([e, hh], -1), p + "eh_proj")
            el = self.expert_lora[L].to_device(False) if L in self.expert_lora else None
            mx = self.layer(L, mx, docs, pos, el)
            mh = rmsnorm(mx, self.w(p + "final_layernorm.weight"), cfg.rms_norm_eps)
            out["mtp_ce_sum"] = float(self._ce_chunks(mh, mtgt, 1.0))
            out["mtp_tokens"] = int((mtgt != -100).sum())
        return out

    def zero_grads(self) -> None:
        """Drop everything accumulated so far (used when a micro-batch produced a non-finite loss)."""
        self.opt.zero_grad(set_to_none=True)
        for el in self.expert_lora.values():
            el.grad = None

    def optimizer_step(self, lr: float | None = None, expert_lr: float | None = None, grad_scale: float = 1.0,
                       clip: float | None = 1.0) -> float:
        """Apply one update.  Returns the pre-clip gradient norm, or NaN if the step was skipped because the
        gradients were not finite (``clip_grad_norm_`` would otherwise turn every parameter into NaN)."""
        params = [t for ab in self.lora.values() for t in ab] + list(self.loop_params.values())
        if grad_scale != 1.0:
            for t in params:
                if t.grad is not None:
                    t.grad.mul_(grad_scale)
        bad = any(t.grad is not None and not torch.isfinite(t.grad).all() for t in params)
        if not bad:
            bad = any(not torch.isfinite(g).all() for el in self.expert_lora.values()
                      for g in (el.grad or {}).values())
        if bad:
            self.zero_grads()
            return float("nan")
        norm = float(torch.nn.utils.clip_grad_norm_(params, clip)) if clip else 0.0
        if not math.isfinite(norm):
            self.zero_grads()
            return float("nan")
        if lr is not None:
            for gp in self.opt.param_groups:
                gp["lr"] = lr
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        lc = self.lcfg
        for el in self.expert_lora.values():
            el.adamw(expert_lr if expert_lr is not None else lc.expert_lr, lc.betas, lc.eps, lc.weight_decay,
                     grad_scale)
        return norm

    # -------------------------------------------------------------------------------------------- state
    def state_dict(self) -> dict:
        sd = {"model_version": "MimiCat V1",
              "lora": {k: (a.detach().cpu(), b.detach().cpu()) for k, (a, b) in self.lora.items()},
              "loop_params": {k: v.detach().cpu() for k, v in self.loop_params.items()},
              "opt": self.opt.state_dict(), "lcfg": self.lcfg.__dict__}
        sd["expert_lora"] = {i: {"p": el.p, "m": el.m, "v": el.v, "step": el.step}
                             for i, el in self.expert_lora.items()}
        return sd

    def load_state_dict(self, sd: dict):
        for k, (a, b) in sd["lora"].items():
            self.lora[k][0].data.copy_(a)
            self.lora[k][1].data.copy_(b)
        for k, v in sd.get("loop_params", {}).items():
            if k in self.loop_params:
                self.loop_params[k].data.copy_(v)
        self.opt.load_state_dict(sd["opt"])
        for i, d in sd.get("expert_lora", {}).items():
            el = self.expert_lora[int(i)]
            for n in ExpertLoRA.NAMES:
                el.p[n].copy_(d["p"][n])
                el.m[n].copy_(d["m"][n])
                el.v[n].copy_(d["v"][n])
            el.step = d["step"]
