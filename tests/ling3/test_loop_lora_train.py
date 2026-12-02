"""Tests for MimiCat V1 Zero-Init Sandwich Loop Adapter inside Ling3LoRATrainer."""

from __future__ import annotations

import torch

from deepinfer.ling3.lora_train import ExpertStore, Ling3LoRATrainer, LoRAConfig

from test_reference import INT4_QCFG, tiny_checkpoint, tiny_config


def _make_trainer(loop_max_r: int = 1, loop_start: int = 1, loop_end: int = 3, device: str = "cpu"):
    cfg = tiny_config(quantization_config=INT4_QCFG)
    ck = tiny_checkpoint(cfg, seed=11, int4=True)
    store = ExpertStore(cfg, device)
    for i in range(cfg.num_hidden_layers + cfg.num_nextn_predict_layers):
        if cfg.is_moe(i):
            store.add_layer(i, ck.__getitem__)
    lc = LoRAConfig(
        rank=4,
        alpha=8.0,
        expert_rank=4,
        expert_alpha=8.0,
        lr=5e-3,
        expert_lr=5e-3,
        train_mtp=True,
        mtp_weight=0.3,
        loop_start=loop_start,
        loop_end=loop_end,
        loop_max_r=loop_max_r,
    )
    tr = Ling3LoRATrainer(cfg, ck.__getitem__, store, lc, device, torch.float32, seed=7)
    return cfg, tr


def _batch(cfg, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    docs = [(0, 13), (13, 28)]
    ids = torch.randint(0, cfg.vocab_size, (28,), generator=g)
    labels = ids.clone()
    labels[:3] = -100
    return ids, labels, docs


def test_mimicat_v1_loop_zero_init_identity() -> None:
    """At step 0 (alpha == 0), Loop R=3 must be mathematically identical to R=1 (zero damage)."""
    cfg, tr_base = _make_trainer(loop_max_r=1)
    _, tr_loop = _make_trainer(loop_max_r=3, loop_start=1, loop_end=3)
    ids, labels, docs = _batch(cfg)

    ev_base = tr_base.eval_loss(ids, labels, docs)
    ev_loop = tr_loop.eval_loss(ids, labels, docs)
    assert abs(ev_base["ce_sum"] - ev_loop["ce_sum"]) < 1e-5
    assert ev_base["tokens"] == ev_loop["tokens"]


def test_mimicat_v1_loop_lora_converges_and_saves_v1_checkpoint() -> None:
    """5-step LoRA training must move alpha away from 0, train step_embed, drop loss, and preserve MimiCat V1."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg, tr = _make_trainer(loop_max_r=3, loop_start=1, loop_end=3, device=device)
    ids, labels, docs = _batch(cfg)

    losses = []
    for _ in range(5):
        m = tr.forward_backward(ids, labels, docs)
        norm = tr.optimizer_step()
        assert norm == norm  # finite
        losses.append(m["loss"])

    # Loss must drop over 5 steps, and alpha must have moved away from 0 so loop gradients flow
    assert losses[-1] < losses[0], f"Expected loss drop, got {losses}"
    alphas = tr.loop_params["alpha"].detach().cpu().tolist()
    assert any(abs(a) > 1e-5 for a in alphas), f"alpha did not update: {alphas}"
    assert float(tr.loop_params["step_embed"].detach().abs().max().item()) > 0.0

    # Checkpoint round-trip keeps version strictly as MimiCat V1
    sd = tr.state_dict()
    assert sd["model_version"] == "MimiCat V1"
    assert "loop_params" in sd and "alpha" in sd["loop_params"]

    _, tr2 = _make_trainer(loop_max_r=3, loop_start=1, loop_end=3, device=device)
    tr2.load_state_dict(sd)
    ev1 = tr.eval_loss(ids, labels, docs)
    ev2 = tr2.eval_loss(ids, labels, docs)
    assert abs(ev1["ce_sum"] - ev2["ce_sum"]) < 1e-4
