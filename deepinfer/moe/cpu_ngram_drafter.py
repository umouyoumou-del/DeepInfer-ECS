"""Zero-VRAM CPU N-gram / Suffix heterogeneous drafter for speculative decoding.

Runs entirely on the host CPU in microseconds (< 20 us per step) to propose
continuation tokens from the prompt and already-generated context, letting the
GPU verify ``k + 1`` tokens in a single batched forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(slots=True)
class SpeculativeStats:
    drafted: int = 0
    accepted: int = 0
    verify_steps: int = 0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted / self.drafted) if self.drafted > 0 else 0.0

    @property
    def mean_tokens_per_step(self) -> float:
        return (
            (self.accepted + self.verify_steps) / self.verify_steps
            if self.verify_steps > 0
            else 1.0
        )


def match_prefix(draft: Sequence[int], target_picks: Sequence[int]) -> int:
    """Return the exact matching prefix length ``m`` between ``draft`` and ``target_picks``."""
    try:
        from deepinfer.moe import aether_ctrl

        if aether_ctrl.available():
            return aether_ctrl.match_prefix(draft, target_picks)
    except Exception:  # noqa: BLE001
        pass
    limit = min(len(draft), len(target_picks))
    m = 0
    while m < limit and draft[m] == target_picks[m]:
        m += 1
    return m


class CPUNgramDrafter:
    """Fast O(1) multi-order suffix matcher on CPU.

    Maintains hash tables mapping ``n``-token tuples (``n`` in ``[n_min, n_max]``)
    to the most recent index immediately following that n-gram in the token stream.
    """

    def __init__(self, *, n_min: int = 2, n_max: int = 5) -> None:
        if n_min < 1 or n_max < n_min:
            raise ValueError(f"invalid n-gram range: n_min={n_min}, n_max={n_max}")
        self.n_min = int(n_min)
        self.n_max = int(n_max)
        self._tables: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(self.n_max - self.n_min + 1)
        ]
        self._tokens: list[int] = []

    def reset(self) -> None:
        for table in self._tables:
            table.clear()
        self._tokens.clear()

    def ingest(self, tokens: Sequence[int]) -> None:
        """Incrementally append tokens and index all new n-grams ending at each position."""
        for tok in tokens:
            t = int(tok)
            self._tokens.append(t)
            end = len(self._tokens)
            # Only index positions that precede the very last token on subsequent lookups;
            # storing `end` lets propose() check `pos < len(self._tokens)` to avoid self-match.
            for idx, n in enumerate(range(self.n_min, self.n_max + 1)):
                if end >= n:
                    key = tuple(self._tokens[end - n : end])
                    # Keep the previous occurrence if we haven't seen a continuation yet,
                    # otherwise overwrite with the most recent position that has >=1 successor.
                    if end < len(self._tokens):
                        self._tables[idx][key] = end
                    else:
                        # Defer indexing the very tip until the next token arrives so we
                        # never overwrite a valid earlier match with an empty tail.
                        pass
            # Now index n-grams ending at end - 1 (which now has at least 1 successor at end - 1)
            prev_end = end - 1
            if prev_end >= self.n_min:
                for idx, n in enumerate(range(self.n_min, self.n_max + 1)):
                    if prev_end >= n:
                        key = tuple(self._tokens[prev_end - n : prev_end])
                        self._tables[idx][key] = prev_end

    @property
    def backend(self) -> str:
        try:
            from deepinfer.moe import aether_ctrl

            if aether_ctrl.available():
                return "aether:init.ae"
        except Exception:  # noqa: BLE001
            pass
        return "python"

    def propose(self, max_len: int) -> list[int]:
        """Propose up to ``max_len`` continuation tokens matching the longest current suffix."""
        if max_len <= 0 or len(self._tokens) < self.n_min:
            return []
        try:
            from deepinfer.moe import aether_ctrl

            if aether_ctrl.available():
                return aether_ctrl.ngram_propose(
                    self._tokens, max_len, n_min=self.n_min, n_max=self.n_max
                )
        except Exception:  # noqa: BLE001
            pass
        cur_len = len(self._tokens)
        for idx in range(len(self._tables) - 1, -1, -1):
            n = self.n_min + idx
            if cur_len < n:
                continue
            key = tuple(self._tokens[cur_len - n : cur_len])
            pos = self._tables[idx].get(key)
            if pos is not None and pos < cur_len:
                avail = min(max_len, cur_len - pos)
                if avail > 0:
                    return self._tokens[pos : pos + avail]
        return []


__all__ = ["CPUNgramDrafter", "SpeculativeStats", "match_prefix"]
