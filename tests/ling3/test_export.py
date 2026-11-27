"""Export test: LoRA merged into a (tiny) BF16 checkpoint equals applying the LoRA at run time; int4 re-export
loads and stays close."""

from __future__ import annotations

import json
import os

import torch
from safetensors.torch import save_file

from deepinfer.ling3.config import Ling3Config
from deepinfer.ling3.export import export
from deepinfer.ling3.int4 import quantize_int4
from deepinfer.ling3.lora_train import ExpertLoRA, ExpertStore, Ling3LoRATrainer, LoRAConfig
from deepinfer.ling3.reference import Ling3Reference
from deepinfer.ling3.weights import CheckpointReader

from test_reference import INT4_QCFG, tiny_checkpoint, tiny_config


def _write(dirname, tensors, cfg_dict):
    os.makedirs(dirname, exist_ok=True)
    names = sorted(tensors)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    wm = {}
    for fn, ns in shards.items():
        save_file({n: tensors[n].contiguous() for n in ns}, os.path.join(dirname, fn))
        wm.update({n: fn for n in ns})
    json.dump({"weight_map": wm}, open(os.path.join(dirname, "model.safetensors.index.json"), "w"))
    json.dump({**cfg_dict, "no_kda_lora": True}, open(os.path.join(dirname, "config.json"), "w"))


def test_export_merges_lora(tmp_path):
    cfg16 = tiny_config()
    ck16 = {k: (v.float() if v.is_floating_point() else v) for k, v in tiny_checkpoint(cfg16, seed=21).items()}
    base = str(tmp_path / "base")
    _write(base, ck16, {k: v for k, v in cfg16.__dict__.items()})
    # trainer runs on the int4 version of the same experts
    cfg4 = tiny_config(quantization_config=INT4_QCFG)
    ck4 = {}
    for k, v in ck16.items():
        if ".mlp.experts." in k:
            pk, sc = quantize_int4(v, 32)
            b = k[: -len(".weight")]
            ck4[b + ".weight_packed"], ck4[b + ".weight_scale"] = pk, sc
        else:
            ck4[k] = v
    store = ExpertStore(cfg4, "cpu")
    for i in range(cfg4.num_hidden_layers + 1):
        if cfg4.is_moe(i):
            store.add_layer(i, ck4.__getitem__)
    lc = LoRAConfig(rank=4, alpha=8, expert_rank=2, expert_alpha=4)
    tr = Ling3LoRATrainer(cfg4, ck4.__getitem__, store, lc, "cpu", torch.float32, seed=5, test_std_b=0.05)
    ckpt = str(tmp_path / "ckpt.pt")
    torch.save(tr.state_dict(), ckpt)

    out16, out4 = str(tmp_path / "v2-bf16"), str(tmp_path / "v2-int4")
    stats = export(base, ckpt, out16, out4, group=32, log=lambda m: None)
    assert stats["lora"] == len(tr.lora) and stats["expert"] > 0

    # merged checkpoint == base weights + runtime LoRA (run the reference on both)
    s, se = lc.scale, lc.expert_scale

    def runtime_get(name):
        t = ck16[name]
        key = name[: -len(".weight")]
        if key in tr.lora:
            a, b = tr.lora[key]
            return t + s * b.detach() @ a.detach()
        if ".mlp.experts." in name:
            parts = name.split(".")
            layer, e, proj = int(parts[2]), int(parts[5]), parts[6]
            an, bn = {"gate_proj": ("ag", "bg"), "up_proj": ("au", "bu"), "down_proj": ("ad", "bd")}[proj]
            p = tr.expert_lora[layer].p
            return t + se * p[bn][e] @ p[an][e]
        return t

    ids = torch.randint(0, cfg16.vocab_size, (1, 15), generator=torch.Generator().manual_seed(4))
    merged = CheckpointReader(out16)
    a, _, _ = Ling3Reference(Ling3Config.from_pretrained(out16), merged.get, "cpu", torch.float32).forward(ids)
    b, _, _ = Ling3Reference(cfg16, runtime_get, "cpu", torch.float32).forward(ids)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)

    # int4 export: loads with the compressed-tensors config and tracks the merged model within int4 noise
    cfg_q = Ling3Config.from_pretrained(out4)
    assert cfg_q.is_int4 and cfg_q.int4_group_size == 32
    q = CheckpointReader(out4)
    assert "model.layers.2.mlp.experts.3.down_proj.weight_packed" in q
    name = "model.layers.4.mlp.experts.7.up_proj"
    pk, sc = quantize_int4(merged.get(name + ".weight"), 32)
    assert torch.equal(q.get(name + ".weight_packed"), pk) and torch.equal(q.get(name + ".weight_scale"), sc)
    c, _, _ = Ling3Reference(cfg_q, q.get, "cpu", torch.float32).forward(ids)
    rel = float((c - a).norm() / a.norm())
    # the same int4 rounding applied to the un-merged base gives the noise floor of this tiny random net
    ck4_base = dict(ck4)
    base_q, _, _ = Ling3Reference(cfg4, ck4_base.__getitem__, "cpu", torch.float32).forward(ids)
    base_f, _, _ = Ling3Reference(cfg16, ck16.__getitem__, "cpu", torch.float32).forward(ids)
    floor = float((base_q - base_f).norm() / base_f.norm())
    assert rel < 1.5 * floor + 0.02, (rel, floor)
    assert set(ExpertLoRA.NAMES) == set(tr.expert_lora[2].p)
