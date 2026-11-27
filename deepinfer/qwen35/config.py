"""Hyper-parameters of a Qwen3.5 GGUF file (arch ``qwen35``)."""

from __future__ import annotations

from dataclasses import dataclass, field


def _as_list(value: object) -> list[int]:
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return []


@dataclass
class Qwen35Config:
    n_layers: int = 32
    hidden_size: int = 2560
    intermediate_size: int = 9216
    vocab_size: int = 248320
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 256
    rms_eps: float = 1e-6
    rope_dim: int = 64
    rope_base: float = 1.0e7
    rope_sections: list[int] = field(default_factory=lambda: [11, 11, 10, 0])
    full_attention_interval: int = 4
    conv_kernel: int = 4
    ssm_state: int = 128
    ssm_groups: int = 16
    ssm_dt_rank: int = 32
    ssm_inner: int = 4096
    context_length: int = 262144
    nextn_layers: int = 0
    arch: str = "qwen35"

    # ---- derived -------------------------------------------------------
    @property
    def key_dim(self) -> int:
        return self.ssm_state * self.ssm_groups

    @property
    def value_dim(self) -> int:
        return self.ssm_state * self.ssm_dt_rank

    @property
    def conv_dim(self) -> int:
        return self.key_dim * 2 + self.value_dim

    @property
    def v_group_ratio(self) -> int:
        return max(1, self.ssm_dt_rank // self.ssm_groups)

    def is_full_attention(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.full_attention_interval == 0

    def layer_types(self) -> list[str]:
        return [
            "full_attention" if self.is_full_attention(i) else "linear_attention"
            for i in range(self.n_layers)
        ]

    # ---- metadata ------------------------------------------------------
    @classmethod
    def from_gguf_metadata(cls, meta: dict) -> "Qwen35Config":
        arch = str(meta.get("general.architecture", "qwen35"))
        prefix = f"{arch}."

        def get(key: str, default):
            return meta.get(prefix + key, default)

        sections = _as_list(get("rope.dimension_sections", []))
        if len(sections) < 4:
            sections = sections + [0] * (4 - len(sections))
        cfg = cls(
            n_layers=int(get("block_count", cls.n_layers)),
            hidden_size=int(get("embedding_length", cls.hidden_size)),
            intermediate_size=int(get("feed_forward_length", cls.intermediate_size)),
            n_heads=int(get("attention.head_count", cls.n_heads)),
            n_kv_heads=int(get("attention.head_count_kv", cls.n_kv_heads)),
            head_dim=int(get("attention.key_length", cls.head_dim)),
            rms_eps=float(get("attention.layer_norm_rms_epsilon", cls.rms_eps)),
            rope_dim=int(get("rope.dimension_count", cls.rope_dim)),
            rope_base=float(get("rope.freq_base", cls.rope_base)),
            rope_sections=sections,
            full_attention_interval=int(get("full_attention_interval", cls.full_attention_interval)),
            conv_kernel=int(get("ssm.conv_kernel", cls.conv_kernel)),
            ssm_state=int(get("ssm.state_size", cls.ssm_state)),
            ssm_groups=int(get("ssm.group_count", cls.ssm_groups)),
            ssm_dt_rank=int(get("ssm.time_step_rank", cls.ssm_dt_rank)),
            ssm_inner=int(get("ssm.inner_size", cls.ssm_inner)),
            context_length=int(get("context_length", cls.context_length)),
            nextn_layers=int(get("nextn_predict_layers", 0)),
            arch=arch,
        )
        # trailing MTP / nextn blocks are dense drafting heads, not part of the trunk
        cfg.n_layers = max(1, cfg.n_layers - cfg.nextn_layers)
        vocab = meta.get("tokenizer.ggml.tokens")
        if isinstance(vocab, list) and vocab:
            cfg.vocab_size = len(vocab)
        return cfg

    def describe(self) -> str:
        full = sum(1 for i in range(self.n_layers) if self.is_full_attention(i))
        return (
            f"qwen35 {self.n_layers}L (trunk, {self.nextn_layers} mtp skipped; "
            f"{full} full-attn / {self.n_layers - full} linear-attn), "
            f"hidden {self.hidden_size}, ff {self.intermediate_size}, "
            f"heads {self.n_heads}/{self.n_kv_heads}x{self.head_dim}, "
            f"delta-net k{self.ssm_groups}x{self.ssm_state} v{self.ssm_dt_rank}x{self.ssm_state} "
            f"conv {self.conv_kernel}, rope {self.rope_dim}/{self.head_dim} @ {self.rope_base:g}, "
            f"vocab {self.vocab_size}"
        )
