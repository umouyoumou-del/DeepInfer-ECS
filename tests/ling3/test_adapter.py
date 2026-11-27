"""MimiCat adapters: the runtime with a LoRA adapter computes the trained model (int4 base + LoRA) exactly."""

from __future__ import annotations

import torch

from deepinfer.ling3.adapter import _from_ckpt, load_adapter, save_adapter
from deepinfer.ling3.reference import Ling3Reference
from deepinfer.ling3.runtime import Ling3Runtime

from test_lora_train import _merged_getter, _setup
from test_reference import tiny_config


def _trained():
    cfg, ck, tr = _setup(expert_rank=4, train_mtp=False)
    lora = {k: (a.detach(), b.detach()) for k, (a, b) in tr.lora.items()}
    elora = {i: el.p for i, el in tr.expert_lora.items()}
    return cfg, ck, tr, lora, elora


def _reference_logits(cfg, ck, tr, lora, elora, ids):
    m = Ling3Reference(tiny_config(), _merged_getter(cfg, ck, tr, lora, elora), "cpu", torch.float32)
    logits, _, _ = m.forward(torch.tensor([ids]))
    return logits[0]


def test_runtime_adapter_matches_merged_reference():
    cfg, ck, tr, lora, elora = _trained()
    ad = _from_ckpt(tr.state_dict())
    assert ad["expert"] and ad["lora"]
    prompt = torch.randint(0, cfg.vocab_size, (21,), generator=torch.Generator().manual_seed(9)).tolist()
    rt = Ling3Runtime("", device="cpu", dtype=torch.float32, getter=ck.__getitem__, cfg=cfg, log=None, adapter=ad)
    ref = _reference_logits(cfg, ck, tr, lora, elora, prompt + [5, 7, 11])
    got = [rt._feed(prompt)]                                   # prefill (grouped MoE with expert LoRA)
    for t in (5, 7, 11):                                       # decode steps (one token each)
        got.append(rt._feed([t]))
    want = torch.stack([ref[len(prompt) - 1], ref[len(prompt)], ref[len(prompt) + 1], ref[len(prompt) + 2]])
    got = torch.stack(got)
    assert float((got - want).norm() / want.norm()) < 1e-4
    base = Ling3Runtime("", device="cpu", dtype=torch.float32, getter=ck.__getitem__, cfg=cfg, log=None)
    assert float((base._feed(prompt) - got[0]).norm() / got[0].norm()) > 1e-3   # the adapter changes the model


def test_adapter_file_round_trip(tmp_path):
    _cfg, _ck, tr, _lora, elora = _trained()
    path = str(tmp_path / "ckpt-7.pt")
    torch.save(tr.state_dict(), path)
    cfg_out = save_adapter(path, str(tmp_path / "ad"), dtype=torch.float32)
    assert cfg_out["rank"] == tr.lcfg.rank and cfg_out["expert_layers"] == sorted(elora)
    a = load_adapter(path)
    b = load_adapter(str(tmp_path / "ad"))
    assert a["scale"] == b["scale"] and a["escale"] == b["escale"] and set(a["lora"]) == set(b["lora"])
    for k in a["lora"]:
        assert torch.equal(a["lora"][k][0], b["lora"][k][0]) and torch.equal(a["lora"][k][1], b["lora"][k][1])
    for i in a["expert"]:
        for n in a["expert"][i]:
            assert torch.equal(a["expert"][i][n], b["expert"][i][n])


def test_fused_decode_with_adapter_on_accelerator():
    dev = None
    try:
        import torch_musa  # noqa: F401
        if torch.musa.is_available():
            dev = "musa"
    except Exception:  # noqa: BLE001
        pass
    if dev is None and torch.cuda.is_available():
        dev = "cuda"
    from deepinfer.ling3 import runtime as R
    if dev is None or R.triton is None:
        import pytest
        pytest.skip("needs an accelerator with Triton")
    cfg, ck, tr, _lora, _elora = _trained()
    ad = _from_ckpt(tr.state_dict())
    prompt = torch.randint(0, cfg.vocab_size, (19,), generator=torch.Generator().manual_seed(10)).tolist()
    outs = {}
    for fast in (False, True):
        rt = Ling3Runtime("", device=dev, dtype=torch.bfloat16, getter=ck.__getitem__, cfg=cfg, log=None, fast=fast,
                          expert_budget_gib=0.0, adapter=ad)
        rt._feed(prompt)
        outs[fast] = torch.stack([rt._feed([t]).float().cpu() for t in (3, 5, 8, 13)])
    a, b = outs[False], outs[True]
    assert float((a - b).norm() / a.norm()) < 3e-2
