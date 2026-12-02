"""9B-A1.5B Sandwich Loop MoE + Hybrid KV (DeltaNet + Full-Attn) prototype & budget model.

Architecture summary:
  - Sandwich layout: Prelude (2 layers) -> Loop Core (12 layers, repeated R=1..max_loops) -> Coda (2 layers)
  - Hybrid KV (3:1): 75% linear-attention DeltaNet blocks (O(1) fixed recurrent state per loop)
                     + 25% Full-Attn blocks (Last-Loop KV write: 1x KV cache regardless of R!)
  - Fine-grained MoE: 96 routed experts (top-4) + 1 shared expert, with per-loop step embedding
    so each recurrent iteration dynamically activates a different expert subset.
  - Token-level HaltingGate: adaptive early-exit so easy tokens exit at R=1 while hard reasoning
    tokens loop up to R=4..6 for 52..76 effective layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LoopMoEConfig:
    hidden_size: int = 3072
    vocab_size: int = 131072
    prelude_layers: int = 2
    core_layers: int = 12
    coda_layers: int = 2
    num_heads: int = 24
    num_kv_heads: int = 4
    full_attn_every: int = 4  # 3:1 Hybrid KV (75% DeltaNet linear-attn, 25% Full-Attn)
    num_routed_experts: int = 96
    top_k: int = 4
    expert_ff: int = 512
    shared_ff: int = 768
    max_loops: int = 4
    halt_threshold: float = 0.85

    @property
    def physical_layers(self) -> int:
        return self.prelude_layers + self.core_layers + self.coda_layers

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    def effective_layers(self, loops: int) -> int:
        return self.prelude_layers + self.core_layers * loops + self.coda_layers

    def param_budget(self, loops: int = 1, *, quant_bpp: float = 4.65) -> dict[str, float]:
        """Return exact total & active parameter counts and Q4_K_M memory/bandwidth budgets."""
        d = self.hidden_size
        hd = self.head_dim
        kv_d = self.num_kv_heads * hd
        n_layers = self.physical_layers
        n_full = sum(1 for i in range(n_layers) if (i + 1) % self.full_attn_every == 0)
        n_lin = n_layers - n_full

        # Per-layer attention/DeltaNet parameter counts
        full_attn_p = d * d + 2 * d * kv_d + d * d  # Q, K, V, O
        lin_attn_p = 3 * d * d + d * d // 4  # Q, K, V/G, O + conv/gate
        attn_total = n_full * full_attn_p + n_lin * lin_attn_p

        # Per-layer MoE FFN parameter counts (SwiGLU: gate, up, down = 3 * d * ff)
        routed_one = 3 * d * self.expert_ff
        shared_one = 3 * d * self.shared_ff
        router_one = d * self.num_routed_experts
        ffn_layer_total = self.num_routed_experts * routed_one + shared_one + router_one
        ffn_layer_active = self.top_k * routed_one + shared_one + router_one

        embed_p = self.vocab_size * d
        lm_head_p = self.vocab_size * d
        total_params = embed_p + lm_head_p + attn_total + n_layers * ffn_layer_total

        # Active params per token for `loops` iterations of the core
        core_full = sum(1 for i in range(self.core_layers) if (i + 1) % self.full_attn_every == 0)
        core_lin = self.core_layers - core_full
        core_attn_active = core_full * full_attn_p + core_lin * lin_attn_p
        edge_attn_active = attn_total - core_attn_active

        active_attn = edge_attn_active + loops * core_attn_active
        active_ffn = (self.prelude_layers + self.coda_layers + loops * self.core_layers) * ffn_layer_active
        active_params = lm_head_p + active_attn + active_ffn

        # Q4_K_M (~4.65 bits/param effective)
        total_gb = total_params * (quant_bpp / 8.0) / 1e9
        active_read_gb = active_params * (quant_bpp / 8.0) / 1e9
        return {
            "total_params_b": total_params / 1e9,
            "active_params_b": active_params / 1e9,
            "effective_layers": float(self.effective_layers(loops)),
            "q4km_total_gb": total_gb,
            "q4km_active_read_gb": active_read_gb,
            "a2_roofline_tps_162gbs": 162.0 / active_read_gb,
        }


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps).to(x.dtype)) * self.weight


class HybridDeltaNetBlock(nn.Module):
    """Lightweight O(1)-state gated linear attention block for Hybrid KV."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.decay = nn.Linear(dim, num_heads, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = F.silu(q).view(bsz, seq, self.num_heads, self.head_dim)
        k = F.normalize(k.view(bsz, seq, self.num_heads, self.head_dim), dim=-1)
        v = v.view(bsz, seq, self.num_heads, self.head_dim)
        g = torch.sigmoid(self.decay(x)).unsqueeze(-1).unsqueeze(-1)  # [B, T, H, 1, 1]

        if state is None:
            state = x.new_zeros(bsz, self.num_heads, self.head_dim, self.head_dim)
        outs = []
        for t in range(seq):
            kt = k[:, t]  # [B, H, D]
            vt = v[:, t]  # [B, H, D]
            qt = q[:, t]  # [B, H, D]
            # Delta rule state update: S = g * S + k^T v
            state = g[:, t] * state + torch.einsum("bhd,bhe->bhde", kt, vt)
            ot = torch.einsum("bhd,bhde->bhe", qt, state)
            outs.append(ot)
        out = torch.stack(outs, dim=1).reshape(bsz, seq, dim)
        return self.o_proj(out), state


class HybridFullAttnBlock(nn.Module):
    """GQA Full-Attention block with Last-Loop KV caching (zero KV bloat across loops)."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        commit_kv: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq, _ = x.shape
        q = self.q_proj(x).view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if kv_cache is not None:
            k_full = torch.cat([kv_cache[0], k], dim=2)
            v_full = torch.cat([kv_cache[1], v], dim=2)
        else:
            k_full, v_full = k, v
        next_cache = (k_full, v_full) if commit_kv else kv_cache
        group = self.num_heads // self.num_kv_heads
        k_rep = k_full.repeat_interleave(group, dim=1)
        v_rep = v_full.repeat_interleave(group, dim=1)
        out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(seq > 1 and kv_cache is None))
        out = out.transpose(1, 2).contiguous().view(bsz, seq, -1)
        return self.o_proj(out), next_cache


class FineGrainedMoEFFN(nn.Module):
    """Fine-grained SwiGLU MoE + 1 Shared Expert (returns routed expert IDs for analysis)."""

    def __init__(self, dim: int, num_experts: int, top_k: int, expert_ff: int, shared_ff: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.shared_gate = nn.Linear(dim, shared_ff, bias=False)
        self.shared_up = nn.Linear(dim, shared_ff, bias=False)
        self.shared_down = nn.Linear(shared_ff, dim, bias=False)
        # Compact batched expert weights [E, ff, dim] / [E, dim, ff]
        self.w_gate = nn.Parameter(torch.empty(num_experts, expert_ff, dim).normal_(0, 0.02))
        self.w_up = nn.Parameter(torch.empty(num_experts, expert_ff, dim).normal_(0, 0.02))
        self.w_down = nn.Parameter(torch.empty(num_experts, dim, expert_ff).normal_(0, 0.02))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq, dim = x.shape
        flat = x.reshape(-1, dim)
        logits = self.router(flat)
        weights, indices = torch.topk(F.softmax(logits, dim=-1), self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)

        routed = torch.zeros_like(flat)
        for k_slot in range(self.top_k):
            e_ids = indices[:, k_slot]
            w_slot = weights[:, k_slot].unsqueeze(-1)
            for eid in torch.unique(e_ids).tolist():
                mask = e_ids == eid
                inp = flat[mask]
                g = F.linear(inp, self.w_gate[eid])
                u = F.linear(inp, self.w_up[eid])
                out = F.linear(F.silu(g) * u, self.w_down[eid])
                routed[mask] += out * w_slot[mask]

        shared = self.shared_down(F.silu(self.shared_gate(flat)) * self.shared_up(flat))
        return (routed + shared).view(bsz, seq, dim), indices.view(bsz, seq, self.top_k)


class HybridLoopLayer(nn.Module):
    def __init__(self, cfg: LoopMoEConfig, is_full_attn: bool) -> None:
        super().__init__()
        self.is_full_attn = is_full_attn
        self.norm1 = RMSNorm(cfg.hidden_size)
        self.attn = (
            HybridFullAttnBlock(cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads)
            if is_full_attn
            else HybridDeltaNetBlock(cfg.hidden_size, cfg.num_heads)
        )
        self.norm2 = RMSNorm(cfg.hidden_size)
        self.moe = FineGrainedMoEFFN(
            cfg.hidden_size, cfg.num_routed_experts, cfg.top_k, cfg.expert_ff, cfg.shared_ff
        )

    def forward(
        self, x: torch.Tensor, state: Any = None, *, commit_kv: bool = True
    ) -> tuple[torch.Tensor, Any, torch.Tensor]:
        if self.is_full_attn:
            h, next_state = self.attn(self.norm1(x), state, commit_kv=commit_kv)
        else:
            h, next_state = self.attn(self.norm1(x), state)
        x = x + h
        m, expert_ids = self.moe(self.norm2(x))
        return x + m, next_state, expert_ids


class LoopMoEModel(nn.Module):
    """Sandwich Loop MoE with Hybrid KV and Token-Level Adaptive Halting Gate."""

    def __init__(self, cfg: LoopMoEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.loop_embed = nn.Embedding(cfg.max_loops, cfg.hidden_size)
        self.prelude = nn.ModuleList(
            [HybridLoopLayer(cfg, (i + 1) % cfg.full_attn_every == 0) for i in range(cfg.prelude_layers)]
        )
        self.core = nn.ModuleList(
            [HybridLoopLayer(cfg, (i + 1) % cfg.full_attn_every == 0) for i in range(cfg.core_layers)]
        )
        self.coda = nn.ModuleList(
            [HybridLoopLayer(cfg, (i + 1) % cfg.full_attn_every == 0) for i in range(cfg.coda_layers)]
        )
        self.halt_gate = nn.Linear(cfg.hidden_size, 1, bias=True)
        self.final_norm = RMSNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        loops: int | None = None,
        adaptive: bool = False,
        cache: dict[str, Any] | None = None,
        yoco_keep_tokens: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if cache is None:
            cache = {"prelude": [None] * len(self.prelude), "core": [None] * len(self.core), "coda": [None] * len(self.coda)}
        max_r = self.cfg.max_loops if loops is None else max(1, min(int(loops), self.cfg.max_loops))
        h = self.embed(input_ids)

        for idx, layer in enumerate(self.prelude):
            h, cache["prelude"][idx], _ = layer(h, cache["prelude"][idx], commit_kv=True)

        loop_expert_history: list[torch.Tensor] = []
        executed_loops = 0
        for r in range(max_r):
            executed_loops = r + 1
            step_vec = self.loop_embed.weight[r].view(1, 1, -1)
            h_in = h + step_vec
            is_last_possible = (r == max_r - 1)
            # Decide if adaptive early-exit fires after this loop (evaluated on mean halt prob)
            for idx, layer in enumerate(self.core):
                # Hybrid KV rule: DeltaNet updates every loop (O(1) state), Full-Attn commits KV only on final loop!
                commit = (not layer.is_full_attn) or is_last_possible
                h_in, cache["core"][idx], eids = layer(h_in, cache["core"][idx], commit_kv=commit)
                if idx == 0:
                    loop_expert_history.append(eids)
            h = h_in
            if adaptive and not is_last_possible:
                halt_prob = float(torch.sigmoid(self.halt_gate(h[:, -1, :])).mean().item())
                do_halt = halt_prob >= self.cfg.halt_threshold
                try:
                    from deepinfer.moe import aether_ctrl

                    if aether_ctrl.available():
                        do_halt = aether_ctrl.should_halt(
                            halt_prob, r, max_r, self.cfg.halt_threshold
                        )
                except Exception:  # noqa: BLE001
                    pass
                if do_halt:
                    # Commit final-loop KV for Full-Attn core layers on early exit
                    for idx, layer in enumerate(self.core):
                        if layer.is_full_attn:
                            _, cache["core"][idx] = layer.attn(layer.norm1(h), cache["core"][idx], commit_kv=True)
                    break

        yoco_dropped = 0
        if yoco_keep_tokens is not None and h.shape[1] > 1:
            from deepinfer.moe.swa_replay import slice_prefill_suffix

            h, yoco_dropped = slice_prefill_suffix(
                h, keep_tokens=int(yoco_keep_tokens), compact=True
            )
        for idx, layer in enumerate(self.coda):
            h, cache["coda"][idx], _ = layer(h, cache["coda"][idx], commit_kv=True)

        logits = self.lm_head(self.final_norm(h))
        info = {
            "executed_loops": executed_loops,
            "effective_layers": self.cfg.effective_layers(executed_loops),
            "loop_expert_history": loop_expert_history,
            "yoco_dropped_prefix": yoco_dropped,
            "cache": cache,
        }
        return logits, info


__all__ = ["LoopMoEConfig", "LoopMoEModel"]
