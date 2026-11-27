"""Qwen3.5 decoder in plain PyTorch (DeepInfer-ECS native path).

Everything is expressed the way ``transformers``' ``modeling_qwen3_5.py`` and
llama.cpp's ``qwen35`` graph do it, so weights load straight out of a GGUF:

* ``attn_q`` of a full-attention layer is ``[hidden, n_heads * 2 * head_dim]``:
  per head it is ``[q (head_dim) | gate (head_dim)]``;
* ``attn_qkv`` of a linear-attention layer is ``[hidden, 2*key_dim + value_dim]``
  and feeds a depthwise causal conv of width ``ssm.conv_kernel`` + SiLU;
* the recurrence is the gated delta rule, with ``g = -exp(A) * softplus(a + dt)``
  and ``beta = sigmoid(b)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- cache
@dataclass
class Qwen35Cache:
    """Per-layer state: page-less KV for full attention, conv + delta state otherwise."""

    cfg: Any
    device: torch.device
    state_dtype: torch.dtype = torch.float32
    devices: list | None = None
    k: list[torch.Tensor | None] = field(default_factory=list)
    v: list[torch.Tensor | None] = field(default_factory=list)
    conv: list[torch.Tensor | None] = field(default_factory=list)
    delta: list[torch.Tensor | None] = field(default_factory=list)
    length: int = 0

    def __post_init__(self) -> None:
        if not self.k:
            self.reset()

    def _device(self, layer: int) -> torch.device:
        if self.devices:
            return torch.device(self.devices[layer])
        return self.device

    def reset(self) -> None:
        cfg = self.cfg
        self.k = [None] * cfg.n_layers
        self.v = [None] * cfg.n_layers
        self.conv = [
            None if cfg.is_full_attention(i) else
            torch.zeros(cfg.conv_kernel - 1, cfg.conv_dim, dtype=self.state_dtype, device=self._device(i))
            for i in range(cfg.n_layers)
        ]
        self.delta = [
            None if cfg.is_full_attention(i) else
            torch.zeros(cfg.ssm_dt_rank, cfg.ssm_state, cfg.ssm_state, dtype=self.state_dtype, device=self._device(i))
            for i in range(cfg.n_layers)
        ]
        self.length = 0

    def kv(self, layer: int):
        return self.k[layer], self.v[layer]

    def append_kv(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        prev_k, prev_v = self.k[layer], self.v[layer]
        if prev_k is not None:
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        self.k[layer], self.v[layer] = k, v
        return k, v

    def nbytes(self) -> int:
        total = 0
        for store in (self.k, self.v, self.conv, self.delta):
            for t in store:
                if t is not None:
                    total += t.numel() * t.element_size()
        return total


# --------------------------------------------------------------------------- helpers
def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        xf = xf * weight.float()
    return xf.to(dtype)


def rope_tables(cfg, positions: torch.Tensor, device, dtype):
    """cos/sin for the rotary part (``cfg.rope_dim``) of the head dimension."""
    dim = cfg.rope_dim
    inv = 1.0 / (cfg.rope_base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    freqs = positions.float()[:, None] * inv[None, :]          # [S, dim/2]
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(dtype)[:, None, :]   # [S,1,dim]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(dtype)[:, None, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    if rotary_dim >= x.shape[-1]:
        rot, rest = x, None
    else:
        rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rot.shape[-1] // 2
    x1, x2 = rot[..., :half], rot[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    out = rot * cos + rotated * sin
    if rest is not None:
        out = torch.cat([out, rest], dim=-1)
    return out


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def linear(x: torch.Tensor, weight) -> torch.Tensor:
    """``x @ W.T``; ``weight`` is either a dense ``[out, in]`` tensor or a
    quantized module (DeepInfer W4A16 GEMV / tiled GEMM kernel)."""
    if isinstance(weight, torch.Tensor):
        return F.linear(x, weight)
    return weight(x)


# --------------------------------------------------------------------------- layers
class Qwen35Model:
    """Weight container + forward.  Not an ``nn.Module``: the tensors are plain dicts
    so a quantized backend can swap them later without touching the math."""

    def __init__(self, cfg, weights: dict[str, Any], device, dtype: torch.dtype = torch.float16,
                 layer_device: list | None = None, head_device=None, layer_dtype: list | None = None):
        self.cfg = cfg
        self.w = weights
        self.device = torch.device(device)
        self.dtype = dtype
        self.layer_device = [torch.device(d) for d in (layer_device or [device] * cfg.n_layers)]
        self.head_device = torch.device(head_device) if head_device is not None else self.layer_device[-1]
        self.layer_dtype = list(layer_dtype or [dtype] * cfg.n_layers)

    # ---- full attention -------------------------------------------------
    def _full_attention(self, layer: int, x: torch.Tensor, cache: Qwen35Cache, cos, sin) -> torch.Tensor:
        cfg, w = self.cfg, self.w
        p = f"blk.{layer}."
        s = x.shape[0]
        qg = linear(x, w[p + "attn_q.weight"])                       # [S, n_heads*2*hd]
        qg = qg.view(s, cfg.n_heads, 2 * cfg.head_dim)
        q, gate = qg.chunk(2, dim=-1)                                # [S, H, hd] each
        k = linear(x, w[p + "attn_k.weight"]).view(s, cfg.n_kv_heads, cfg.head_dim)
        v = linear(x, w[p + "attn_v.weight"]).view(s, cfg.n_kv_heads, cfg.head_dim)

        q = rms_norm(q, w[p + "attn_q_norm.weight"], cfg.rms_eps)
        k = rms_norm(k, w[p + "attn_k_norm.weight"], cfg.rms_eps)
        q = apply_rope(q, cos, sin, cfg.rope_dim)
        k = apply_rope(k, cos, sin, cfg.rope_dim)

        # [S, H, hd] -> [1, H, S, hd]
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        k_all, v_all = cache.append_kv(layer, k, v)

        rep = cfg.n_heads // cfg.n_kv_heads
        k_rep = k_all.repeat_interleave(rep, dim=1) if rep > 1 else k_all
        v_rep = v_all.repeat_interleave(rep, dim=1) if rep > 1 else v_all
        out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, is_causal=(s > 1), scale=1.0 / math.sqrt(cfg.head_dim)
        )
        out = out.squeeze(0).transpose(0, 1).reshape(s, cfg.n_heads * cfg.head_dim)
        out = out * torch.sigmoid(gate.reshape(s, cfg.n_heads * cfg.head_dim))
        return linear(out, w[p + "attn_output.weight"])

    # ---- gated delta net ------------------------------------------------
    def _linear_attention(self, layer: int, x: torch.Tensor, cache: Qwen35Cache) -> torch.Tensor:
        cfg, w = self.cfg, self.w
        p = f"blk.{layer}."
        s = x.shape[0]

        qkv = linear(x, w[p + "attn_qkv.weight"])                    # [S, conv_dim]
        z = linear(x, w[p + "attn_gate.weight"])                     # [S, value_dim]
        beta = torch.sigmoid(linear(x, w[p + "ssm_beta.weight"]))     # [S, n_v]
        a = linear(x, w[p + "ssm_alpha.weight"])                      # [S, n_v]
        g = w[p + "ssm_a"].float() * F.softplus(a.float() + w[p + "ssm_dt.bias"].float())

        conv_w = w[p + "ssm_conv1d.weight"].to(torch.float32)         # [kernel, conv_dim]
        prev = cache.conv[layer]
        prev = prev.to(torch.float32) if prev is not None else torch.zeros(
            0, cfg.conv_dim, dtype=torch.float32, device=qkv.device)
        stream = torch.cat([prev, qkv.float()], dim=0)               # [k-1+S, conv_dim]
        keep = cfg.conv_kernel - 1
        cache.conv[layer] = (stream[-keep:].to(cache.state_dtype) if keep > 0 else
                             torch.zeros(0, cfg.conv_dim, dtype=cache.state_dtype, device=stream.device))
        mixed = torch.zeros(s, cfg.conv_dim, dtype=torch.float32, device=stream.device)
        for tap in range(cfg.conv_kernel):
            mixed += stream[tap:tap + s] * conv_w[tap][None, :]
        mixed = F.silu(mixed).to(x.dtype)

        q, k, v = torch.split(mixed, [cfg.key_dim, cfg.key_dim, cfg.value_dim], dim=-1)
        q = q.view(s, cfg.ssm_groups, cfg.ssm_state)
        k = k.view(s, cfg.ssm_groups, cfg.ssm_state)
        v = v.view(s, cfg.ssm_dt_rank, cfg.ssm_state)

        ratio = cfg.v_group_ratio
        if ratio > 1:
            # llama.cpp lays the value heads out as blocks of the key heads
            # (k0..k15, k0..k15), *not* interleaved (k0,k0,k1,k1,...): the 2B
            # cannot tell the two apart, the 4B/9B decode to garbage with the
            # interleaved order.
            import os
            if os.environ.get("QWEN35_HEAD_MAP", "tile") == "tile":
                q = q.repeat(1, ratio, 1)
                k = k.repeat(1, ratio, 1)
            else:
                q = q.repeat_interleave(ratio, dim=1)
                k = k.repeat_interleave(ratio, dim=1)

        q = l2norm(q.float()) / math.sqrt(cfg.ssm_state)
        k = l2norm(k.float())
        beta_f = beta.float()
        v_f = v.float()
        state = cache.delta[layer].to(torch.float32)

        out = torch.empty(s, cfg.ssm_dt_rank, cfg.ssm_state, dtype=torch.float32, device=stream.device)
        for t in range(s):
            decay = g[t].exp()[:, None, None]                         # [n_v,1,1]
            state = state * decay
            k_t = k[t]                                                # [n_v, d_k]
            v_t = v_f[t]
            kv_mem = (state * k_t[:, :, None]).sum(dim=1)             # [n_v, d_v]
            delta = (v_t - kv_mem) * beta_f[t][:, None]
            state = state + k_t[:, :, None] * delta[:, None, :]
            out[t] = (state * q[t][:, :, None]).sum(dim=1)

        cache.delta[layer] = state.to(cache.state_dtype)
        out = out.to(x.dtype)

        # gated RMSNorm over head_v_dim, then SiLU gate z, then out_proj
        zf = z.view(s, cfg.ssm_dt_rank, cfg.ssm_state)
        n = rms_norm(out, w[p + "ssm_norm.weight"], cfg.rms_eps)
        n = n * F.silu(zf)
        return linear(n.reshape(s, cfg.value_dim), w[p + "ssm_out.weight"])

    # ---- mlp ------------------------------------------------------------
    def _mlp(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        p = f"blk.{layer}."
        gate = linear(x, self.w[p + "ffn_gate.weight"])
        up = linear(x, self.w[p + "ffn_up.weight"])
        return linear(F.silu(gate) * up, self.w[p + "ffn_down.weight"])

    # ---- forward --------------------------------------------------------
    def forward(self, ids: torch.Tensor, cache: Qwen35Cache, start_pos: int = 0,
                trace: list | None = None) -> torch.Tensor:
        cfg = self.cfg
        import time as _time
        x = F.embedding(ids, self.w["token_embd.weight"])
        positions_cpu = torch.arange(start_pos, start_pos + ids.shape[0])
        rope_cache: dict = {}

        def rope_for(dev):
            key = str(dev)
            if key not in rope_cache:
                rope_cache[key] = rope_tables(cfg, positions_cpu.to(dev), dev, x.dtype)
            return rope_cache[key]

        for layer in range(cfg.n_layers):
            p = f"blk.{layer}."
            dev = self.layer_device[layer]
            ldtype = self.layer_dtype[layer]
            if x.device != dev:
                x = x.to(dev)
            xc = x.to(ldtype) if x.dtype != ldtype else x
            h = rms_norm(xc, self.w[p + "attn_norm.weight"], cfg.rms_eps)
            _t_layer = _time.perf_counter()
            if cfg.is_full_attention(layer):
                cos, sin = rope_for(dev)
                out = self._full_attention(layer, h, cache, cos, sin)
            else:
                out = self._linear_attention(layer, h, cache)
            x = x + out.to(x.dtype)
            xc = x.to(ldtype) if x.dtype != ldtype else x
            h2 = rms_norm(xc, self.w[p + "post_attention_norm.weight"], cfg.rms_eps)
            x = x + self._mlp(layer, h2).to(x.dtype)
            if trace is not None:
                torch.cuda.synchronize()
                trace.append((layer, cfg.is_full_attention(layer),
                              round((_time.perf_counter() - _t_layer) * 1000, 2)))

        if x.device != self.head_device:
            x = x.to(self.head_device)
        x = rms_norm(x, self.w["output_norm.weight"], cfg.rms_eps)
        head = self.w.get("output.weight")
        if head is None:                      # tied embeddings
            head = self.w["token_embd.weight"]
        return linear(x, head)

    def weight_bytes(self) -> int:
        total = 0
        for value in self.w.values():
            if isinstance(value, torch.Tensor):
                total += value.numel() * value.element_size()
            elif hasattr(value, "packed"):
                total += value.packed.numel() + value.scales.numel() * value.scales.element_size()
        return int(total)
