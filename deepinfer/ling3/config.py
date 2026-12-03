"""Ling-3.0 (``BailingMoeV3ForCausalLM``, model_type ``bailing_hybrid``) configuration."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields


@dataclass
class Ling3Config:
    vocab_size: int = 157184
    hidden_size: int = 2560
    num_hidden_layers: int = 42
    num_attention_heads: int = 32
    head_dim: int = 128
    intermediate_size: int = 6144
    moe_intermediate_size: int = 768
    moe_shared_expert_intermediate_size: int = 768
    num_experts: int = 512
    num_shared_experts: int = 1
    num_experts_per_tok: int = 8
    n_group: int = 8
    topk_group: int = 4
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    first_k_dense_replace: int = 2
    layer_group_size: int = 6
    kv_lora_rank: int = 512
    q_lora_rank: int | None = None
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    rope_theta: float = 6_000_000.0
    rope_scaling: dict | None = None
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 262144
    short_conv_kernel_size: int = 4
    kda_safe_gate: bool = True
    kda_lower_bound: float | None = -5.0
    gated_attention_proj_granularity_type: str | None = "head_wise"
    num_nextn_predict_layers: int = 1
    expert_swiglu_limit_list: list = field(default_factory=list)
    share_expert_swiglu_limit_list: list = field(default_factory=list)
    tie_word_embeddings: bool = False
    eos_token_id: int = 156895
    pad_token_id: int = 156892
    quantization_config: dict | None = None
    loop_start: int = 0
    loop_end: int = 0
    loop_max_r: int = 1
    loop_halt_threshold: float = 0.85

    @classmethod
    def from_dict(cls, d: dict) -> "Ling3Config":
        known = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in known})
        if cfg.q_lora_rank is not None:
            raise NotImplementedError("Ling-3.0 flash uses q_lora_rank=None; low-rank q is not implemented")
        if not d.get("no_kda_lora", True):
            raise NotImplementedError("KDA gate LoRA (no_kda_lora=False) is not implemented")
        return cfg

    @classmethod
    def from_pretrained(cls, path: str) -> "Ling3Config":
        p = os.path.join(path, "config.json") if os.path.isdir(path) else path
        with open(p, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    # ---------------------------------------------------------------------------------------- layout
    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def kda_lower_bound_effective(self) -> float | None:
        return self.kda_lower_bound if self.kda_safe_gate else None

    def is_mla(self, layer: int) -> bool:
        """MLA (softmax) layers: every ``layer_group_size``-th layer, plus the tail and the MTP layer."""
        if layer >= self.num_hidden_layers:
            return True
        g = self.layer_group_size
        return (layer + 1) % g == 0 or layer >= self.num_hidden_layers // g * g

    @property
    def has_loop(self) -> bool:
        return self.loop_max_r > 1 and 0 <= self.loop_start < self.loop_end <= self.num_hidden_layers

    def is_moe(self, layer: int) -> bool:
        return self.num_experts is not None and layer >= self.first_k_dense_replace

    @property
    def mla_layers(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if self.is_mla(i)]

    @property
    def kda_layers(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if not self.is_mla(i)]

    def expert_limit(self, layer: int) -> float | None:
        return _limit(self.expert_swiglu_limit_list, layer)

    def shared_limit(self, layer: int) -> float | None:
        return _limit(self.share_expert_swiglu_limit_list, layer)

    @property
    def rope_mscale(self) -> float:
        """Softmax scale multiplier for YaRN rope scaling (1.0 without scaling)."""
        rs = self.rope_scaling or {}
        factor, mscale_all = float(rs.get("factor", 1.0)), float(rs.get("mscale_all_dim", 0) or 0)
        if factor <= 1.0 or not mscale_all:
            return 1.0
        import math
        m = 0.1 * mscale_all * math.log(factor) + 1.0
        return m * m

    @property
    def is_int4(self) -> bool:
        q = self.quantization_config or {}
        return q.get("quant_method") == "compressed-tensors" and q.get("format") == "pack-quantized"

    @property
    def int4_group_size(self) -> int:
        q = self.quantization_config or {}
        for grp in (q.get("config_groups") or {}).values():
            w = grp.get("weights") or {}
            if w.get("num_bits") == 4:
                if not w.get("symmetric", True):
                    raise NotImplementedError("asymmetric int4 is not implemented")
                return int(w.get("group_size") or 128)
        return 32


def _limit(lst: list, layer: int) -> float | None:
    if not lst or layer >= len(lst) or lst[layer] in (None, 0):
        return None
    return float(lst[layer])
