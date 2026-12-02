"""Dynamic EPLB (Expert Parallel Load Balancing) Hot-Expert Tracker for MimiCat V1 / Ling-3.0.

Inspired by DeepSeek's ``deepseek-ai/DeepInfer`` EPLB mechanism:
instead of picking restricted experts solely from static ``expert_bias``,
tracks EMA routing mass & activation counts on real prompts/CoT traces to
select the highest-coverage Top-K resident expert subset per MoE layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(slots=True)
class CoverageReport:
    layer: int
    k_selected: int
    num_experts: int
    routable_mass: float


class EPLBTracker:
    """EMA router-mass tracker for dynamic hot-expert selection & load balancing."""

    def __init__(self, num_layers: int, num_experts: int, *, ema_decay: float = 0.9) -> None:
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.ema_decay = float(ema_decay)
        self.mass = torch.zeros((self.num_layers, self.num_experts), dtype=torch.float64)
        self.hits = torch.zeros((self.num_layers, self.num_experts), dtype=torch.int64)
        self.updates = [0] * self.num_layers

    def observe(self, layer: int, expert_indices: torch.Tensor, expert_weights: torch.Tensor) -> None:
        """Accumulate observed top-k routing indices and probability weights for ``layer``."""
        idx = expert_indices.detach().reshape(-1).to(device="cpu", dtype=torch.long)
        wts = expert_weights.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
        step_mass = torch.zeros(self.num_experts, dtype=torch.float64)
        step_mass.scatter_add_(0, idx, wts)
        step_hits = torch.zeros(self.num_experts, dtype=torch.int64)
        step_hits.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))
        if self.updates[layer] == 0:
            self.mass[layer] = step_mass
        else:
            d = self.ema_decay
            self.mass[layer].mul_(d).add_(step_mass, alpha=1.0 - d)
        self.hits[layer].add_(step_hits)
        self.updates[layer] += 1

    def select_hot_subset(self, layer: int, k: int) -> list[int]:
        """Return sorted global expert IDs for the Top-K hottest experts in ``layer``."""
        k_eff = min(max(1, int(k)), self.num_experts)
        scores = self.mass[layer]
        if float(scores.sum().item()) <= 0.0:
            return list(range(k_eff))
        top = torch.topk(scores, k_eff).indices.tolist()
        return sorted(int(e) for e in top)

    def coverage(self, layer: int, subset: Sequence[int]) -> CoverageReport:
        """Compute fraction of total observed router probability mass captured by ``subset``."""
        scores = self.mass[layer]
        total = float(scores.sum().item())
        if total <= 0.0:
            return CoverageReport(layer, len(subset), self.num_experts, 0.0)
        captured = float(scores[list(subset)].sum().item())
        return CoverageReport(layer, len(subset), self.num_experts, captured / total)


__all__ = ["CoverageReport", "EPLBTracker"]
