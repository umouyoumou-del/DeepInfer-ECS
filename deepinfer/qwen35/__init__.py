"""Native Qwen3.5 (arch ``qwen35``) execution path for DeepInfer-ECS.

Qwen3.5 is a hybrid decoder: most layers are gated delta-net linear attention
("linear_attention"), every ``full_attention_interval``-th layer is ordinary
GQA attention with per-head Q/K RMSNorm, an output gate folded into ``q_proj``
and partial rotary (25 %% of ``head_dim``).

This package reads llama.cpp-style GGUF tensor names directly, so a
``Qwen3.5-*.gguf`` / ``Nyx-RP-9B-*.gguf`` file runs here without a
conversion step and without llama.cpp:

    from deepinfer.qwen35 import Qwen35GGUFRuntime
    rt = Qwen35GGUFRuntime("Nyx-RP-9B-Q4_K_M.gguf")
    print(rt.generate_text("Hello", max_new_tokens=64))
"""

from __future__ import annotations

from .config import Qwen35Config
from .runtime import Qwen35GGUFRuntime, is_qwen35_gguf

__all__ = ["Qwen35Config", "Qwen35GGUFRuntime", "is_qwen35_gguf"]
