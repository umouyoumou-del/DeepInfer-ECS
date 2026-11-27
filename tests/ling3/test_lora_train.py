"""CPU tests of the streaming LoRA trainer against plain autograd through the reference with merged weights."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from deepinfer.ling3.int4 import dequant_int4
from deepinfer.ling3.lora_train import ExpertLoRA, ExpertStore, Ling3LoRATrainer, LoRAConfig
from deepinfer.ling3.reference import Ling3Cache, Ling3Reference, rmsnorm

from test_reference import INT4_QCFG, tiny_checkpoint, tiny_config


def _setup(expert_rank=4, train_mtp=True):
    cfg = tiny_config(quantization_config=INT4_QCFG)
    ck = tiny_checkpoint(cfg, seed=11, int4=True)
    store = ExpertStore(cfg, "cpu")
    for i in range(cfg.num_hidden_layers + cfg.num_nextn_predict_layers):
        if cfg.is_moe(i):
            store.add_layer(i, ck.__getitem__)
    lc = LoRAConfig(rank=4, alpha=8, expert_rank=expert_rank, expert_alpha=8, train_mtp=train_mtp, mtp_weight=0.3)
    tr = Ling3LoRATrainer(cfg, ck.__getitem__, store, lc, "cpu", torch.float32, seed=3, test_std_b=0.05)
    return cfg, ck, tr


def _merged_getter(cfg, ck, tr, lora, elora):
    """name -> differentiable merged tensor (W + s B A) for the reference model."""
    s, se = tr.lcfg.scale, tr.lcfg.expert_scale

    def get(name: str):
        if ".mlp.experts." in name:
            layer = int(name.split(".")[2])
            e = int(name.split(".")[5])
            proj = name.split(".")[6]
            base = name[: -len(".weight")]
            w = dequant_int4(ck[base + ".weight_packed"], ck[base + ".weight_scale"], 32, torch.float32)
            if elora and layer in elora:
                a, b = {"gate_proj": ("ag", "bg"), "up_proj": ("au", "bu"), "down_proj": ("ad", "bd")}[proj]
                w = w + se * elora[layer][b][e] @ elora[layer][a][e]
            return w
        t = ck[name].float() if ck[name].is_floating_point() else ck[name]
        key = name[: -len(".weight")] if name.endswith(".weight") else None
        if key in lora:
            a, b = lora[key]
            t = t + s * b @ a
        return t
    return get


def _reference_loss(cfg, ck, tr, ids, labels, docs, lora, elora, mtp_weight):
    get = _merged_getter(cfg, ck, tr, lora, elora)
    ref_cfg = tiny_config()                       # experts arrive as dense (dequantised + merged) weights
    total, mtp_total = 0.0, 0.0
    tgt = tr.shifted_targets(labels, docs, 1)
    mtgt = tr.shifted_targets(labels, docs, 2)
    n1, n2 = int((tgt != -100).sum()), int((mtgt != -100).sum())
    for s, e in docs:
        m = Ling3Reference(ref_cfg, get, "cpu", torch.float32)
        logits, hn, _ = m.forward(ids[s:e].unsqueeze(0))
        t1 = tgt[s:e]
        total = total + F.cross_entropy(logits[0], t1, ignore_index=-100, reduction="sum") / n1
        if mtp_weight:
            nxt = torch.cat([ids[s + 1:e], ids[s:s + 1]]).unsqueeze(0)
            ml = m.mtp(hn.detach(), nxt, Ling3Cache(), 0)
            mtp_total = mtp_total + F.cross_entropy(ml[0], mtgt[s:e], ignore_index=-100, reduction="sum") / n2
    return total, mtp_total


def _batch(cfg, seed=0):
    g = torch.Generator().manual_seed(seed)
    docs = [(0, 13), (13, 30), (30, 37)]
    ids = torch.randint(0, cfg.vocab_size, (37,), generator=g)
    labels = ids.clone()
    labels[:4] = -100                              # prompt tokens of doc 0 are not targets
    labels[13:18] = -100
    return ids, labels, docs


def test_trainer_matches_autograd_reference():
    cfg, ck, tr = _setup()
    ids, labels, docs = _batch(cfg)
    out = tr.forward_backward(ids, labels, docs)
    # reference with clones of the same LoRA parameters
    lora = {k: (a.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True))
            for k, (a, b) in tr.lora.items()}
    elora = {i: {n: el.p[n].clone().requires_grad_(True) for n in ExpertLoRA.NAMES} for i, el in tr.expert_lora.items()}
    ref, ref_mtp = _reference_loss(cfg, ck, tr, ids, labels, docs, lora, elora, tr.lcfg.mtp_weight)
    (ref + tr.lcfg.mtp_weight * ref_mtp).backward()
    assert abs(out["loss"] - float(ref)) < 1e-4 * max(1.0, abs(float(ref))), (out["loss"], float(ref))
    assert abs(out["mtp_loss"] - float(ref_mtp)) < 1e-4 * max(1.0, abs(float(ref_mtp)))
    # The trainer sums in a different order than the reference (grouped bmm instead of a per-expert loop,
    # chunked cross-entropy instead of one backward), so gradients agree to ~3 digits in fp32 and the exact
    # error depends on the BLAS.  Compare per-tensor relative norms: a real bug shows up at percent level.
    TOL = 5e-3

    def rel(got, want):
        return float((got - want).norm() / (want.norm() + 1e-12))

    n_checked = 0
    for k, (a, b) in tr.lora.items():
        ra, rb = lora[k]
        if ra.grad is None:                        # e.g. MTP-only params when the target is masked
            assert a.grad is None or float(a.grad.abs().max()) == 0.0
            continue
        assert rel(a.grad, ra.grad) < TOL, f"{k}.A rel {rel(a.grad, ra.grad)}"
        assert rel(b.grad, rb.grad) < TOL, f"{k}.B rel {rel(b.grad, rb.grad)}"
        n_checked += 1
    assert n_checked > 20
    for i, el in tr.expert_lora.items():
        for n in ExpertLoRA.NAMES:
            r = rel(el.grad[n], elora[i][n].grad)
            assert r < TOL, f"layer {i} expert {n} rel {r}"


def test_no_expert_lora_and_no_mtp():
    cfg, ck, tr = _setup(expert_rank=0, train_mtp=False)
    ids, labels, docs = _batch(cfg, seed=1)
    out = tr.forward_backward(ids, labels, docs)
    lora = {k: (a.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True))
            for k, (a, b) in tr.lora.items()}
    ref, _ = _reference_loss(cfg, ck, tr, ids, labels, docs, lora, {}, 0.0)
    ref.backward()
    assert abs(out["loss"] - float(ref)) < 1e-4 * max(1.0, abs(float(ref)))
    k = "model.layers.3.attention.q_proj"
    torch.testing.assert_close(tr.lora[k][1].grad, lora[k][1].grad, rtol=2e-3, atol=2e-5)


def test_training_reduces_loss_and_state_roundtrip():
    cfg, ck, tr = _setup()
    ids, labels, docs = _batch(cfg, seed=2)
    losses = []
    for _ in range(6):
        losses.append(tr.forward_backward(ids, labels, docs)["loss"])
        tr.optimizer_step(lr=3e-3, expert_lr=3e-3)
    assert losses[-1] < losses[0] - 0.05, losses
    sd = tr.state_dict()
    _, _, tr2 = _setup()
    tr2.load_state_dict(sd)
    a = tr.forward_backward(ids, labels, docs)["loss"]
    b = tr2.forward_backward(ids, labels, docs)["loss"]
    assert abs(a - b) < 1e-6


def test_expert_adamw_matches_torch():
    cfg = tiny_config()
    el = ExpertLoRA(cfg, 2, "cpu", torch.Generator().manual_seed(0), std_b=0.1)
    ref = {n: el.p[n].clone().requires_grad_(True) for n in ExpertLoRA.NAMES}
    opt = torch.optim.AdamW(list(ref.values()), lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        grads = {n: torch.randn(el.p[n].shape, generator=g) for n in ExpertLoRA.NAMES}
        el.grad = {n: grads[n].clone() for n in ExpertLoRA.NAMES}
        el.adamw(1e-2, (0.9, 0.999), 1e-8, 0.01)
        for n in ExpertLoRA.NAMES:
            ref[n].grad = grads[n].clone()
        opt.step()
    for n in ExpertLoRA.NAMES:
        torch.testing.assert_close(el.p[n], ref[n].detach(), rtol=1e-5, atol=1e-6)


def test_frozen_bottom_layers():
    cfg, ck, tr = _setup()
    lc = LoRAConfig(rank=4, alpha=8, expert_rank=2, expert_alpha=4, train_mtp=True, mtp_weight=0.3,
                    first_trained_layer=4)
    store = tr.experts
    tr2 = Ling3LoRATrainer(cfg, ck.__getitem__, store, lc, "cpu", torch.float32, seed=3, test_std_b=0.05)
    assert all(int(k.split(".")[2]) >= 4 for k in tr2.lora)
    assert min(tr2.expert_lora) >= 4
    ids, labels, docs = _batch(cfg, seed=4)
    out = tr2.forward_backward(ids, labels, docs)
    assert out["loss"] > 0
    grads = [a.grad for a, _ in tr2.lora.values() if a.grad is not None]
    assert len(grads) == len(tr2.lora)                    # every trained layer got a gradient
    tr2.optimizer_step(lr=1e-3, expert_lr=1e-3)


def test_varlen_kda_plumbing_matches_per_document():
    """A kda_fn that advertises varlen gets the whole packed batch plus cu_seqlens; splitting it there must
    reproduce the per-document path (i.e. the boundaries we pass are right)."""
    from deepinfer.ling3.kda import kda_chunk
    cfg = tiny_config(quantization_config=INT4_QCFG)
    ck = tiny_checkpoint(cfg, seed=51, int4=True)
    store = ExpertStore(cfg, "cpu")
    for i in range(cfg.num_hidden_layers + cfg.num_nextn_predict_layers):
        if cfg.is_moe(i):
            store.add_layer(i, ck.__getitem__)
    lc = LoRAConfig(rank=4, alpha=8, expert_rank=0, train_mtp=False, mtp_weight=0.0)

    def per_doc(q, k, v, g, b, s):
        return kda_chunk(q, k, v, g, b, state=s, chunk=8)

    def varlen(q, k, v, g, b, s, cu=None):
        outs = []
        bounds = cu.tolist()
        for a, z in zip(bounds[:-1], bounds[1:]):
            o, _ = kda_chunk(q[:, a:z], k[:, a:z], v[:, a:z], g[:, a:z], b[:, a:z], state=None, chunk=8)
            outs.append(o)
        return torch.cat(outs, 1), None
    varlen.varlen = True

    ids, labels, docs = _batch(cfg, seed=7)
    res = {}
    for name, fn in (("per_doc", per_doc), ("varlen", varlen)):
        tr = Ling3LoRATrainer(cfg, ck.__getitem__, store, lc, "cpu", torch.float32, seed=9, kda_fn=fn,
                              test_std_b=0.05)
        res[name] = tr.forward_backward(ids, labels, docs)["loss"]
        res[name + "_grad"] = tr.lora["model.layers.0.attention.q_proj"][1].grad.clone()
    assert abs(res["per_doc"] - res["varlen"]) < 1e-6, res
    torch.testing.assert_close(res["per_doc_grad"], res["varlen_grad"], rtol=1e-5, atol=1e-7)
