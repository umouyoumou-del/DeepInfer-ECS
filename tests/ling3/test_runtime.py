"""CPU tests of the baseline Ling-3.0 runtime: greedy parity with the reference, prefix reuse, int4 banks."""

from __future__ import annotations

import torch

from deepinfer.ling3.reference import Ling3Reference
from deepinfer.ling3.runtime import Ling3Runtime, SamplingParams, sample

from test_reference import INT4_QCFG, tiny_checkpoint, tiny_config

GREEDY = SamplingParams(temperature=0.0)


def _rt(cfg, ck, **kw):
    return Ling3Runtime("", device="cpu", dtype=torch.float32, getter=ck.__getitem__, cfg=cfg, log=None, **kw)


def _ref_greedy(cfg, ck, prompt, n):
    m = Ling3Reference(cfg, ck.__getitem__, "cpu", torch.float32)
    ids = list(prompt)
    for _ in range(n):
        logits, _, _ = m.forward(torch.tensor([ids]))
        ids.append(int(logits[0, -1].argmax()))
    return ids[len(prompt):]


def test_greedy_matches_reference():
    cfg = tiny_config()
    ck = tiny_checkpoint(cfg, seed=31)
    prompt = torch.randint(0, cfg.vocab_size, (19,), generator=torch.Generator().manual_seed(1)).tolist()
    out, st = _rt(cfg, ck).generate(prompt, GREEDY, max_new_tokens=8)
    assert out == _ref_greedy(cfg, ck, prompt, 8)
    assert st.completion_tokens == 8 and st.reused_tokens == 0


def test_prefill_chunking_is_exact():
    cfg = tiny_config()
    ck = tiny_checkpoint(cfg, seed=32)
    prompt = torch.randint(0, cfg.vocab_size, (45,), generator=torch.Generator().manual_seed(2)).tolist()
    a, _ = _rt(cfg, ck).generate(prompt, GREEDY, max_new_tokens=5)
    b, _ = _rt(cfg, ck, prefill_chunk=16).generate(prompt, GREEDY, max_new_tokens=5)
    assert a == b


def test_prefix_reuse_continuation_and_rewrite():
    cfg = tiny_config()
    ck = tiny_checkpoint(cfg, seed=33)
    g = torch.Generator().manual_seed(3)
    p1 = torch.randint(0, cfg.vocab_size, (21,), generator=g).tolist()
    rt = _rt(cfg, ck)
    out1, _ = rt.generate(p1, GREEDY, max_new_tokens=6)
    # chat continuation: previous prompt + reply + new turn -> everything is reused
    p2 = p1 + out1 + torch.randint(0, cfg.vocab_size, (7,), generator=g).tolist()
    out2, st2 = rt.generate(p2, GREEDY, max_new_tokens=5)
    assert st2.reused_tokens == len(p1) + len(out1)
    assert out2 == _rt(cfg, ck).generate(p2, GREEDY, max_new_tokens=5)[0]
    # the client rewrote the last reply (e.g. dropped the reasoning): restart from the prompt-end snapshot
    p3 = p2 + [9, 9]
    rt.generate(p2 + [1, 2, 3], GREEDY, max_new_tokens=2)
    out3, st3 = rt.generate(p3, GREEDY, max_new_tokens=4)
    assert st3.reused_tokens >= len(p1) + len(out1)
    assert out3 == _rt(cfg, ck).generate(p3, GREEDY, max_new_tokens=4)[0]


def test_int4_bank_matches_reference():
    cfg = tiny_config(quantization_config=INT4_QCFG)
    ck = tiny_checkpoint(cfg, seed=34, int4=True)
    prompt = torch.randint(0, cfg.vocab_size, (17,), generator=torch.Generator().manual_seed(4)).tolist()
    rt = _rt(cfg, ck)
    assert rt.model.bank is not None
    out, _ = rt.generate(prompt, GREEDY, max_new_tokens=6)
    assert out == _ref_greedy(cfg, ck, prompt, 6)


def test_sampler_chain():
    logits = torch.tensor([5.0, 4.0, 1.0, 0.0, -1.0])
    g = torch.Generator().manual_seed(0)
    picks = {sample(logits.clone(), SamplingParams(temperature=1.0, top_k=2, top_p=1.0), g) for _ in range(50)}
    assert picks == {0, 1}
    picks = {sample(logits.clone(), SamplingParams(temperature=1.0, top_k=5, top_p=0.5), g) for _ in range(50)}
    assert picks == {0}
    assert sample(logits.clone(), SamplingParams(temperature=0.0), g) == 0


def test_fused_decode_matches_reference_on_accelerator():
    dev = None
    try:
        import torch_musa  # noqa: F401
        if torch.musa.is_available():
            dev = "musa"
    except Exception:  # noqa: BLE001
        pass
    if dev is None and torch.cuda.is_available():
        dev = "cuda"
    if dev is None:
        import pytest
        pytest.skip("needs an accelerator")
    cfg = tiny_config(quantization_config=INT4_QCFG)
    ck = tiny_checkpoint(cfg, seed=35, int4=True)
    prompt = torch.randint(0, cfg.vocab_size, (23,), generator=torch.Generator().manual_seed(5)).tolist()
    outs = {}
    for fast in (False, True):
        rt = Ling3Runtime("", device=dev, dtype=torch.bfloat16, getter=ck.__getitem__, cfg=cfg, log=None, fast=fast,
                          expert_budget_gib=0.0)                     # every layer host-resident: UVA path
        rt.generate(prompt, GREEDY, max_new_tokens=1)
        logits = []
        for t in [7, 11, 13, 17, 19]:                                # teacher-forced decode steps
            logits.append(rt._feed([t]).float().cpu())
        outs[fast] = torch.stack(logits)
    a, b = outs[False], outs[True]
    assert float((a - b).norm() / a.norm()) < 3e-2


def test_checkpoint_snapshots_reuse_a_shorter_prefix():
    cfg = tiny_config()
    ck = tiny_checkpoint(cfg, seed=36)
    g = torch.Generator().manual_seed(6)
    p1 = torch.randint(0, cfg.vocab_size, (30,), generator=g).tolist()
    rt = _rt(cfg, ck, prefill_chunk=8)
    out1, _ = rt.generate(p1, GREEDY, max_new_tokens=3, checkpoints=[5, 12])
    assert {5, 12} <= set(rt.snaps) and rt.sticky == 5
    assert out1 == _rt(cfg, ck).generate(p1, GREEDY, max_new_tokens=3)[0]       # cutting the feed is exact
    # a prompt sharing only the first 12 tokens restarts from that checkpoint instead of from scratch
    p2 = p1[:12] + torch.randint(0, cfg.vocab_size, (9,), generator=g).tolist()
    out2, st2 = rt.generate(p2, GREEDY, max_new_tokens=4)
    assert st2.reused_tokens == 12
    assert out2 == _rt(cfg, ck).generate(p2, GREEDY, max_new_tokens=4)[0]
    # a growing chat adds snapshots; old ones are evicted but the sticky checkpoint stays
    p, out = p2, out2
    for i in range(6):
        p = p + out + [i + 1, i + 2]
        out, st = rt.generate(p, GREEDY, max_new_tokens=2)
        assert st.reused_tokens == len(p) - 2
    assert 5 in rt.snaps and len(rt.snaps) <= rt.max_snaps
    p3 = p1[:7] + [3, 1, 4]
    out3, st3 = rt.generate(p3, GREEDY, max_new_tokens=3)
    assert st3.reused_tokens == 5
    assert out3 == _rt(cfg, ck).generate(p3, GREEDY, max_new_tokens=3)[0]


def test_whole_layer_prefill_matches_group_gather():
    cfg = tiny_config(quantization_config=INT4_QCFG)
    ck = tiny_checkpoint(cfg, seed=37, int4=True)
    prompt = torch.randint(0, cfg.vocab_size, (40,), generator=torch.Generator().manual_seed(7)).tolist()
    outs = []
    for whole in (10 ** 9, 1):
        rt = _rt(cfg, ck)
        rt.model.WHOLE_LAYER_TOKENS = whole
        outs.append(rt.generate(prompt, GREEDY, max_new_tokens=5)[0])
    assert outs[0] == outs[1] == _ref_greedy(cfg, ck, prompt, 5)


def test_whole_layer_prefill_on_accelerator():
    dev = "cuda" if torch.cuda.is_available() else None
    try:
        import torch_musa  # noqa: F401
        if torch.musa.is_available():
            dev = "musa"
    except Exception:  # noqa: BLE001
        pass
    if dev is None:
        import pytest
        pytest.skip("needs an accelerator")
    cfg = tiny_config(quantization_config=INT4_QCFG)
    ck = tiny_checkpoint(cfg, seed=38, int4=True)
    prompt = torch.randint(0, cfg.vocab_size, (48,), generator=torch.Generator().manual_seed(8)).tolist()
    logits = []
    for whole in (10 ** 9, 1):
        rt = Ling3Runtime("", device=dev, dtype=torch.bfloat16, getter=ck.__getitem__, cfg=cfg, log=None,
                          expert_budget_gib=0.0)                     # every layer host-resident
        rt.model.WHOLE_LAYER_TOKENS = whole
        logits.append(rt._feed(prompt).float().cpu())
    assert torch.equal(logits[0], logits[1])


def test_attention_query_split_is_exact(monkeypatch):
    from deepinfer.ling3 import attn
    g = torch.Generator().manual_seed(12)
    q = torch.randn(1, 4, 300, 24, generator=g)
    k = torch.randn(1, 4, 700, 24, generator=g)
    v = torch.randn(1, 4, 700, 16, generator=g)
    full = attn.causal_attention(q, k, v, 0.2)                            # queries = the last 300 positions
    square = attn.causal_attention(q, k[:, :, :300], v[:, :, :300], 0.2)  # T == S
    monkeypatch.setattr(attn, "MAX_SCORE_BYTES", 4 * 4 * 100 * 300)       # forces blocks of <= 100 queries
    assert torch.allclose(full, attn.causal_attention(q, k, v, 0.2), atol=1e-5)
    assert torch.allclose(square, attn.causal_attention(q, k[:, :, :300], v[:, :, :300], 0.2), atol=1e-5)


def test_prefix_cache_restores_a_system_prompt_across_conversations():
    cfg = tiny_config()
    ck = tiny_checkpoint(cfg, seed=39)
    g = torch.Generator().manual_seed(13)
    system = torch.randint(0, cfg.vocab_size, (40,), generator=g).tolist()
    rt = _rt(cfg, ck, prefill_chunk=16)
    rt.prefix_cache_min = 16
    p1 = system + torch.randint(0, cfg.vocab_size, (9,), generator=g).tolist()
    rt.generate(p1, GREEDY, max_new_tokens=3, checkpoints=[len(system)])
    assert len(rt.prefix_cache) == 1
    other = torch.randint(0, cfg.vocab_size, (30,), generator=g).tolist()       # another client in between
    rt.generate(other, GREEDY, max_new_tokens=3)
    assert rt.ids[:len(system)] != system
    p3 = system + torch.randint(0, cfg.vocab_size, (11,), generator=g).tolist()
    out3, st3 = rt.generate(p3, GREEDY, max_new_tokens=4, checkpoints=[len(system)])
    assert st3.reused_tokens == len(system)
    assert out3 == _rt(cfg, ck).generate(p3, GREEDY, max_new_tokens=4)[0]
    out3b, _ = rt.generate(p3, GREEDY, max_new_tokens=4)                          # entries are not aliased
    assert out3b == out3
