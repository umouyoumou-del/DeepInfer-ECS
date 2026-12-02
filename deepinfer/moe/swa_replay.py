"""SWA Bounded Suffix Replay (YOCO Prefill Truncation) for DeepInfer-ECS.

Inspired by ``deepseek-ai/DeepInfer``:
  - ``DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact``
  - ``DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140``

After lower layers (or Hybrid KDA / MLA encoder layers) compress the full
prompt of length ``T`` into KV / recurrent states, upper decoder / Coda layers
only need to replay the bounded trailing suffix of ``keep_tokens`` tokens
during prefill, reducing upper-layer FFN / MoE prefill FLOPs from ``O(T)`` to
``O(keep_tokens)``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SWAReplayConfig:
    compact: bool = False
    keep_tokens: int = 140

    @classmethod
    def from_env(cls) -> "SWAReplayConfig":
        mode = os.environ.get("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "off").strip().lower()
        keep = int(os.environ.get("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS", "140"))
        return cls(compact=(mode == "compact"), keep_tokens=max(1, keep))


def compute_replay_window(
    prompt_len: int,
    *,
    keep_tokens: int = 140,
    compact: bool = True,
) -> int:
    """Return the bounded suffix length to replay, delegating to init.ae when loaded."""
    if prompt_len <= 0:
        return 0
    try:
        from deepinfer.moe import aether_ctrl

        if aether_ctrl.available():
            return aether_ctrl.swa_replay_window(
                prompt_len, keep_tokens=keep_tokens, compact=compact
            )
    except Exception:  # noqa: BLE001
        pass
    if not compact or keep_tokens <= 0 or prompt_len <= keep_tokens:
        return int(prompt_len)
    return int(keep_tokens)


def slice_prefill_suffix(
    hidden: torch.Tensor,
    *,
    keep_tokens: int = 140,
    compact: bool = True,
) -> tuple[torch.Tensor, int]:
    """Slice ``hidden`` (shape ``[B, T, D]`` or ``[T, D]``) to its trailing bounded suffix.

    Returns ``(sliced_hidden, dropped_prefix_tokens)``.
    """
    seq_dim = -2
    seq_len = int(hidden.shape[seq_dim])
    keep = compute_replay_window(seq_len, keep_tokens=keep_tokens, compact=compact)
    if keep >= seq_len:
        return hidden, 0
    dropped = seq_len - keep
    if hidden.ndim == 3:
        return hidden[:, -keep:, :].contiguous(), dropped
    return hidden[-keep:, :].contiguous(), dropped


__all__ = ["SWAReplayConfig", "compute_replay_window", "slice_prefill_suffix"]
