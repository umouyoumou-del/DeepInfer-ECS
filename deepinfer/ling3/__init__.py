"""Ling-3.0 (``BailingMoeV3ForCausalLM``) for DeepInfer-ECS — base of MimiCat V2.

inclusionAI/Ling-3.0-flash (MIT): 124B total / 5.1B active hybrid-linear MoE.

* 42 layers, hidden 2560: 35 Kimi Delta Attention (KDA) layers and 7 gated MLA layers (every 6th);
  layers 0-1 are dense SwiGLU, the rest MoE with 512 routed experts (top-8 of 4 groups) + 1 shared expert;
* one MTP layer (index 42) for speculative decoding;
* the int4 release quantises only the routed experts (compressed-tensors, symmetric, group 32).

``reference`` is the plain-PyTorch ground truth (CPU / CUDA / MUSA); the fast path builds on it.
"""

from __future__ import annotations

from .config import Ling3Config

__all__ = ["Ling3Config"]
