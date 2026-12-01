"""Unit tests for CPU N-gram heterogeneous drafter and lossless speculative verification."""

from __future__ import annotations

import torch

from deepinfer.moe.cpu_ngram_drafter import CPUNgramDrafter, SpeculativeStats, match_prefix
from deepinfer.moe.deepseek_v2_runtime import _crop_dynamic_cache, _new_dynamic_cache


def test_cpu_ngram_drafter_proposes_longest_suffix() -> None:
    drafter = CPUNgramDrafter(n_min=2, n_max=4)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30]
    drafter.ingest(prompt)
    draft = drafter.propose(max_len=4)
    assert draft == [40, 50, 60, 70]

    # After ingesting 40, 50, continuation shifts smoothly to 60, 70, 80
    drafter.ingest([40, 50])
    assert drafter.propose(max_len=3) == [60, 70, 80]


def test_cpu_ngram_drafter_no_self_match_on_unique_tail() -> None:
    drafter = CPUNgramDrafter(n_min=2, n_max=4)
    drafter.ingest([1, 2, 3, 4, 5])
    assert drafter.propose(max_len=8) == []


def test_match_prefix_and_stats() -> None:
    assert match_prefix([1, 2, 3], [1, 2, 3, 9]) == 3
    assert match_prefix([1, 2, 3], [1, 9, 3, 4]) == 1
    assert match_prefix([1, 2, 3], [8, 2, 3, 4]) == 0
    st = SpeculativeStats(drafted=16, accepted=12, verify_steps=2)
    assert abs(st.acceptance_rate - 0.75) < 1e-6
    assert abs(st.mean_tokens_per_step - 7.0) < 1e-6


def test_crop_dynamic_cache_truncates_cleanly() -> None:
    cache = _new_dynamic_cache()
    k = torch.randn(1, 4, 10, 16)
    v = torch.randn(1, 4, 10, 16)
    cache.update(k, v, layer_idx=0)
    assert cache.get_seq_length(0) == 10
    _crop_dynamic_cache(cache, 6)
    assert cache.get_seq_length(0) == 6
