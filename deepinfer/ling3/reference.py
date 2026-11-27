"""Plain-PyTorch Ling-3.0 forward pass: the ground truth for the fast path and the trainer.

Semantics follow inclusionAI's vLLM implementation (``bailing_moe_v3.py``), which also clamps the SwiGLU of
the tail layers (``expert_swiglu_limit_list`` / ``share_expert_swiglu_limit_list``)::

    act = silu(gate).clamp(max=L) * up.clamp(-L, L)

Weights come from a name -> tensor getter, so BF16 checkpoints and the compressed-tensors int4 checkpoint
(routed experts only) work alike; int4 experts are dequantised on use.  Activations stay BF16 between ops
with fp32 norms/softmax/recurrence, like the reference kernels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F

from .config import Ling3Config
from .int4 import dequant_int4
from .kda import gated_rmsnorm, kda_layer_core, short_conv

Getter = Callable[[str], torch.Tensor]


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.linear(x, w.to(x.dtype))


def swiglu(x, gate_w, up_w, down_w, limit: float | None):
    g, u = F.silu(linear(x, gate_w).float()), linear(x, up_w).float()
    if limit is not None:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    return linear((g * u).to(x.dtype), down_w)


def rope_cos_sin(positions: torch.Tensor, dim: int, theta: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    f = positions.to(device=device, dtype=torch.float32)[..., None] * inv          # [..., dim/2]
    return f.cos(), f.sin()


def rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """GPT-J style rotation of pairs (x[2i], x[2i+1]); x ``[B, T, H, D]``, cos/sin ``[B, T, D/2]``."""
    xf = x.float().view(*x.shape[:-1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), -1).flatten(-2).to(x.dtype)


def route(h: torch.Tensor, gate_w: torch.Tensor, bias: torch.Tensor, cfg: Ling3Config):
    """Sigmoid scores, bias-corrected group-limited top-k.  h ``[N, D]`` -> (idx [N, k], weight fp32 [N, k])."""
    logits = F.linear(h.float(), gate_w.float())
    scores = torch.sigmoid(logits)
    sel = scores + bias.float()
    N, E = sel.shape
    grp = sel.view(N, cfg.n_group, E // cfg.n_group).topk(2, dim=-1).values.sum(-1)
    gidx = grp.topk(cfg.topk_group, dim=-1).indices
    gmask = torch.zeros_like(grp).scatter_(1, gidx, 1.0).bool()
    emask = gmask.unsqueeze(-1).expand(N, cfg.n_group, E // cfg.n_group).reshape(N, E)
    idx = sel.masked_fill(~emask, float("-inf")).topk(cfg.num_experts_per_tok, dim=-1).indices
    w = scores.gather(1, idx)
    if cfg.norm_topk_prob:
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
    return idx, w * cfg.routed_scaling_factor


@dataclass
class Ling3Cache:
    """Per-sequence decode state.  MLA: normalised latent ``c`` [B, S, 512] and roped ``k_pe`` [B, S, 64];
    KDA: recurrent state [B, H, K, V] fp32 and the three conv states [B, C, W-1]."""
    mla: dict = field(default_factory=dict)
    kda: dict = field(default_factory=dict)
    pos: int = 0


class Ling3Reference:
    def __init__(self, cfg: Ling3Config, get: Getter, device="cpu", dtype=torch.bfloat16):
        self.cfg, self._get, self.device, self.dtype = cfg, get, torch.device(device), dtype
        self._cache: dict[str, torch.Tensor] = {}

    # --------------------------------------------------------------------------------------- weights
    def w(self, name: str) -> torch.Tensor:
        t = self._cache.get(name)
        if t is None:
            t = self._get(name).to(self.device)
            if t.is_floating_point() and t.dtype != torch.float32:
                t = t.to(self.dtype)
            self._cache[name] = t
        return t

    def expert(self, layer: int, e: int, proj: str) -> torch.Tensor:
        base = f"model.layers.{layer}.mlp.experts.{e}.{proj}"
        if self.cfg.is_int4:
            return dequant_int4(self._get(base + ".weight_packed").to(self.device),
                                self._get(base + ".weight_scale").to(self.device),
                                self.cfg.int4_group_size, self.dtype)
        return self._get(base + ".weight").to(self.device, self.dtype)

    # --------------------------------------------------------------------------------------- blocks
    def mla(self, layer: int, h: torch.Tensor, cache: Ling3Cache, positions: torch.Tensor) -> torch.Tensor:
        cfg, p = self.cfg, f"model.layers.{layer}.attention."
        B, T, _ = h.shape
        H, dn, dr, dv, r = cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim, \
            cfg.kv_lora_rank
        q = linear(h, self.w(p + "q_proj.weight")).view(B, T, H, dn + dr)
        q_nope, q_pe = q[..., :dn], q[..., dn:]
        ckv = linear(h, self.w(p + "kv_a_proj_with_mqa.weight"))
        c = rmsnorm(ckv[..., :r], self.w(p + "kv_a_layernorm.weight"), cfg.rms_norm_eps)
        cos, sin = rope_cos_sin(positions, dr, cfg.rope_theta, h.device)
        q_pe = rope_interleaved(q_pe, cos, sin)
        k_pe = rope_interleaved(ckv[..., r:].unsqueeze(2), cos, sin).squeeze(2)
        st = cache.mla.get(layer)
        if st is not None:
            c_all, kpe_all = torch.cat([st[0], c], 1), torch.cat([st[1], k_pe], 1)
        else:
            c_all, kpe_all = c, k_pe
        cache.mla[layer] = (c_all, kpe_all)
        S = c_all.shape[1]
        kv = linear(c_all, self.w(p + "kv_b_proj.weight")).view(B, S, H, dn + dv)
        k = torch.cat([kv[..., :dn], kpe_all.unsqueeze(2).expand(B, S, H, dr)], -1)
        v = kv[..., dn:]
        qf = torch.cat([q_nope, q_pe], -1)
        scale = (dn + dr) ** -0.5 * cfg.rope_mscale
        att = torch.einsum("bthd,bshd->bhts", qf.float(), k.float()) * scale
        past = S - T
        mask = torch.arange(S, device=h.device)[None, :] > (past + torch.arange(T, device=h.device))[:, None]
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        o = torch.einsum("bhts,bshd->bthd", att, v.float()).to(h.dtype)
        if cfg.gated_attention_proj_granularity_type == "head_wise":
            o = o * torch.sigmoid(linear(h, self.w(p + "g_proj.weight")).float()).to(h.dtype).unsqueeze(-1)
        elif cfg.gated_attention_proj_granularity_type == "element_wise":
            o = o * torch.sigmoid(linear(h, self.w(p + "g_proj.weight")).float()).to(h.dtype).view(B, T, H, dv)
        return linear(o.reshape(B, T, H * dv), self.w(p + "dense.weight"))

    def kda(self, layer: int, h: torch.Tensor, cache: Ling3Cache, chunked: bool = True) -> torch.Tensor:
        cfg, p = self.cfg, f"model.layers.{layer}.attention."
        B, T, _ = h.shape
        H, D = cfg.num_attention_heads, cfg.head_dim
        st = cache.kda.get(layer, (None, None, None, None))
        q, cq = short_conv(linear(h, self.w(p + "q_proj.weight")), self.w(p + "q_conv1d.weight"), st[1])
        k, ck = short_conv(linear(h, self.w(p + "k_proj.weight")), self.w(p + "k_conv1d.weight"), st[2])
        v, cv = short_conv(linear(h, self.w(p + "v_proj.weight")), self.w(p + "v_conv1d.weight"), st[3])
        f = linear(h, self.w(p + "f_proj.weight")).view(B, T, H, D)
        b = linear(h, self.w(p + "b_proj.weight"))
        o, S = kda_layer_core(q.view(B, T, H, D), k.view(B, T, H, D), v.view(B, T, H, D), f, b,
                              self.w(p + "A_log"), self.w(p + "dt_bias"), cfg.kda_lower_bound_effective,
                              state=st[0], chunked=chunked)
        cache.kda[layer] = (S, cq, ck, cv)
        o = o.to(h.dtype)
        g = linear(h, self.w(p + "g_proj.weight")).view(B, T, H, D)
        o = gated_rmsnorm(o, g, self.w(p + "o_norm.weight"), cfg.rms_norm_eps).to(h.dtype)
        return linear(o.reshape(B, T, H * D), self.w(p + "o_proj.weight"))

    def moe(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        cfg, p = self.cfg, f"model.layers.{layer}.mlp."
        B, T, D = h.shape
        x = h.reshape(-1, D)
        idx, wts = route(x, self.w(p + "gate.weight"), self.w(p + "gate.expert_bias"), cfg)
        y = torch.zeros(x.shape[0], D, dtype=torch.float32, device=h.device)
        lim = cfg.expert_limit(layer)
        for e in idx.unique().tolist():
            # contiguous: torch_musa's index_add_ mis-reads strided index tensors (as_tuple returns column views)
            rows, slot = (t.contiguous() for t in (idx == e).nonzero(as_tuple=True))
            out = swiglu(x[rows], self.expert(layer, e, "gate_proj"), self.expert(layer, e, "up_proj"),
                         self.expert(layer, e, "down_proj"), lim)
            y.index_add_(0, rows, out.float() * wts[rows, slot].unsqueeze(-1))
        y = y.to(h.dtype)
        if cfg.num_shared_experts:
            y = y + swiglu(x, self.w(p + "shared_experts.gate_proj.weight"), self.w(p + "shared_experts.up_proj.weight"),
                           self.w(p + "shared_experts.down_proj.weight"), cfg.shared_limit(layer))
        return y.view(B, T, D)

    def dense_mlp(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        p = f"model.layers.{layer}.mlp."
        return swiglu(h, self.w(p + "gate_proj.weight"), self.w(p + "up_proj.weight"), self.w(p + "down_proj.weight"),
                      None)

    def layer(self, i: int, x: torch.Tensor, cache: Ling3Cache, positions: torch.Tensor, chunked=True):
        cfg, p = self.cfg, f"model.layers.{i}."
        h = rmsnorm(x, self.w(p + "input_layernorm.weight"), cfg.rms_norm_eps)
        x = x + (self.mla(i, h, cache, positions) if cfg.is_mla(i) else self.kda(i, h, cache, chunked))
        h = rmsnorm(x, self.w(p + "post_attention_layernorm.weight"), cfg.rms_norm_eps)
        return x + (self.moe(i, h) if cfg.is_moe(i) else self.dense_mlp(i, h))

    # --------------------------------------------------------------------------------------- model
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.device), self.w("model.word_embeddings.weight"))

    def run_layers(self, ids: torch.Tensor, cache: Ling3Cache, chunked=True, layers: int | None = None):
        """ids ``[B, T]`` -> final-normed hidden [B, T, D] (cache advanced by T)."""
        B, T = ids.shape
        positions = (cache.pos + torch.arange(T, device=self.device)).expand(B, T)
        x = self.embed(ids)
        for i in range(self.cfg.num_hidden_layers if layers is None else layers):
            x = self.layer(i, x, cache, positions, chunked)
        cache.pos += T
        return rmsnorm(x, self.w("model.norm.weight"), self.cfg.rms_norm_eps)

    def head(self, hn: torch.Tensor) -> torch.Tensor:
        return linear(hn, self.w("lm_head.weight")).float()

    def forward(self, ids: torch.Tensor, cache: Ling3Cache | None = None, chunked=True, layers: int | None = None):
        """ids ``[B, T]`` -> (fp32 logits [B, T, V], final-normed hidden [B, T, D], cache)."""
        cache = cache or Ling3Cache()
        hn = self.run_layers(ids, cache, chunked, layers)
        return self.head(hn), hn, cache

    def mtp(self, hidden: torch.Tensor, next_ids: torch.Tensor, cache: Ling3Cache, start_pos: int):
        """MTP head: final-normed hidden at t and the token at t+1 -> logits for t+2."""
        cfg = self.cfg
        L = cfg.num_hidden_layers
        p = f"model.layers.{L}."
        B, T, _ = hidden.shape
        e = rmsnorm(self.embed(next_ids), self.w(p + "enorm.weight"), cfg.rms_norm_eps)
        hh = rmsnorm(hidden, self.w(p + "hnorm.weight"), cfg.rms_norm_eps)
        x = linear(torch.cat([e, hh], -1), self.w(p + "eh_proj.weight"))
        positions = (start_pos + torch.arange(T, device=self.device)).expand(B, T)
        x = self.layer(L, x, cache, positions)
        x = rmsnorm(x, self.w(p + "final_layernorm.weight"), cfg.rms_norm_eps)
        return linear(x, self.w("lm_head.weight")).float()
