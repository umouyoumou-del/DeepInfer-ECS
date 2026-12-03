"""End-to-end verification of MimiCat V1 (120B parameter-preserving) Sandwich Loop dataset, trainer, adapter & export."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from deepinfer.ling3.adapter import load_adapter, save_adapter
from deepinfer.ling3.build_mimicat_loop_dataset import (
    build_seed_records,
    convert_local_jsonl,
    format_ling_tool_call,
    main as build_ds_main,
)
from deepinfer.ling3.config import Ling3Config
from deepinfer.ling3.export import export
from deepinfer.ling3.int4 import quantize_int4
from deepinfer.ling3.lora_train import ExpertStore, Ling3LoRATrainer, LoRAConfig
from deepinfer.ling3.runtime import Ling3Runtime
from deepinfer.ling3.server import WEB_SEARCH_TOOL, parse_tool_calls
from deepinfer.ling3.train_mimicat_v1_loop_cot import (
    count_loop_controller_params,
    encode_row,
    load_chat_template,
    pack_microbatches,
)

from test_reference import INT4_QCFG, tiny_checkpoint, tiny_config


def test_dataset_builder_trilingual_tools_and_local_conversion(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "seed_loop.jsonl"
    rc = build_ds_main(["--mode", "seed", "--out", str(out_jsonl), "--implicit-ratio", "0.4"])
    assert rc == 0
    assert out_jsonl.is_file()
    manifest = json.loads(out_jsonl.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_records"] >= 10
    assert manifest["implicit_loop_records"] >= 1
    assert set(manifest["language_distribution"]) >= {"zh", "en", "ja"}
    assert set(manifest["target_loops_distribution"]) >= {"1", "2", "3"}

    # Verify tool_call formatting parses cleanly with server.py's exact parser
    tc_markup = format_ling_tool_call("web_search", {"query": "MimiCat V1 120B Loop"})
    _, parsed = parse_tool_calls(tc_markup, [WEB_SEARCH_TOOL])
    assert len(parsed) == 1
    assert parsed[0]["name"] == "web_search"
    assert parsed[0]["arguments"] == {"query": "MimiCat V1 120B Loop"}

    # Verify local R1-distill & prompt-response conversion
    raw_in = tmp_path / "raw_r1.jsonl"
    raw_in.write_text(
        json.dumps({"input": "1+1等于几？", "reasoning_content": "先算1加1得2。", "content": "2"}) + "\n"
        + json.dumps({"prompt": "Say hi.", "response": "Hi there!", "target_loops": 1}) + "\n",
        encoding="utf-8",
    )
    conv = convert_local_jsonl([raw_in], implicit_ratio=0.0, persona_prob=1.0)
    assert len(conv) == 2
    assert any("<think>" in r["messages"][-1]["content"] and r["target_loops"] == 3 for r in conv)
    assert any(r["target_loops"] == 1 and not r["enable_thinking"] for r in conv)


def test_chat_template_encoding_and_packed_microbatches() -> None:
    tpl = load_chat_template(None)
    rows = build_seed_records(seed=11)
    # Byte-level toy encoder deterministic for testing
    enc_fn = lambda s: [b % 90 + 4 for b in s.encode("utf-8")][:96]
    encoded = [e for r in rows if (e := encode_row(enc_fn, tpl, r, eos_id=2, max_seq_len=256)) is not None]
    assert len(encoded) == len(rows)
    for ids, labels, tl in encoded:
        assert len(ids) == len(labels)
        assert labels[0] == -100  # prompt masked
        assert labels[-1] == 2    # EOS supervised
        assert tl in (1, 2, 3)

    batches = pack_microbatches(encoded, seq_budget=300, shuffle=True, seed=7)
    assert len(batches) >= 2
    assert sum(len(b.docs) for b in batches) == len(encoded)
    for b in batches:
        assert b.ids.numel() <= 300
        assert len(b.docs) == len(b.doc_target_loops)


def test_halt_gate_supervision_and_120b_loop_adapter_export_roundtrip(tmp_path: Path) -> None:
    cfg16 = tiny_config()
    ck16 = {k: (v.float() if v.is_floating_point() else v) for k, v in tiny_checkpoint(cfg16, seed=31).items()}
    base_dir = tmp_path / "base_bf16"
    os.makedirs(base_dir, exist_ok=True)
    names = sorted(ck16)
    save_file({n: ck16[n].contiguous() for n in names}, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {n: "model-00001-of-00001.safetensors" for n in names}}), encoding="utf-8"
    )
    (base_dir / "config.json").write_text(json.dumps({**cfg16.__dict__, "no_kda_lora": True}), encoding="utf-8")

    cfg4 = tiny_config(quantization_config=INT4_QCFG)
    ck4 = {}
    for k, v in ck16.items():
        if ".mlp.experts." in k:
            pk, sc = quantize_int4(v, 32)
            b = k[: -len(".weight")]
            ck4[b + ".weight_packed"], ck4[b + ".weight_scale"] = pk, sc
        else:
            ck4[k] = v

    store = ExpertStore(cfg4, "cpu", pin=False)
    for i in range(cfg4.num_hidden_layers + cfg4.num_nextn_predict_layers):
        if cfg4.is_moe(i):
            store.add_layer(i, ck4.__getitem__)

    lcfg = LoRAConfig(
        rank=4, alpha=8.0, expert_rank=0, lr=2e-2, train_mtp=False, mtp_weight=0.0,
        first_trained_layer=1, loop_start=1, loop_end=3, loop_max_r=3, halt_loss_weight=0.5,
    )
    tr = Ling3LoRATrainer(cfg4, ck4.__getitem__, store, lcfg, "cpu", torch.float32, seed=5, test_std_b=0.05)
    pstats = count_loop_controller_params(tr)
    assert pstats["duplicated_base_layers"] == 0
    assert pstats["loop_controller_params"] < 512

    g = torch.Generator().manual_seed(17)
    ids = torch.randint(0, cfg4.vocab_size, (24,), generator=g)
    labels = ids.clone()
    labels[:3] = -100
    labels[12:15] = -100
    docs = [(0, 12), (12, 24)]
    doc_tloops = [1, 3]  # doc 0 = fast exit (halt=1), doc 1 = deep loop (halt=0)

    halt_losses = []
    for _ in range(4):
        m = tr.forward_backward(ids, labels, docs, doc_target_loops=doc_tloops)
        halt_losses.append(m["halt_loss"])
        assert tr.loop_params["halt_w"].grad is not None
        assert float(tr.loop_params["halt_w"].grad.abs().max().item()) > 0.0
        tr.optimizer_step()
    assert halt_losses[-1] < halt_losses[0], f"Expected halt BCE to drop, got {halt_losses}"

    # Save checkpoint & adapter directory, verify Loop controller round-trips and runs in Ling3Runtime
    ckpt_path = str(tmp_path / "loop_ckpt.pt")
    ad_dir = str(tmp_path / "loop_adapter")
    torch.save(tr.state_dict(), ckpt_path)
    acfg = save_adapter(ckpt_path, ad_dir, dtype=torch.float32)
    assert set(acfg["loop_tensors"]) == {"alpha", "halt_b", "halt_w", "step_embed"}
    loaded_ad = load_adapter(ad_dir)
    assert torch.allclose(loaded_ad["loop"]["alpha"], tr.loop_params["alpha"].detach().cpu())

    # Verify Ling3Runtime prefill + single-token decode with _LoopPassCache matches full sequence!
    rt = Ling3Runtime("", device="cpu", dtype=torch.float32, getter=ck4.__getitem__, cfg=cfg4, log=None, adapter=ad_dir)
    assert rt.adapter_info["loop_active"] is True
    rt.model.adaptive_loop = False
    seq = [3, 7, 11, 15, 19, 23, 27]
    rt_full = Ling3Runtime("", device="cpu", dtype=torch.float32, getter=ck4.__getitem__, cfg=cfg4, log=None, adapter=ad_dir)
    rt_full.model.adaptive_loop = False
    want_last = rt_full._feed(seq)

    rt._feed(seq[:-2])
    rt._feed([seq[-2]])
    got_last = rt._feed([seq[-1]])
    torch.testing.assert_close(got_last, want_last, rtol=1e-4, atol=1e-4)

    # Verify adaptive early-exit triggers via init.ae ctrl_should_halt when halt_b is strongly positive
    rt.model.adaptive_loop = True
    rt.model.loop_params["halt_b"].fill_(6.0)
    _ = rt._feed([29])
    assert rt.model.loop_early_exits >= 1

    # Verify full BF16 & INT4 export preserves exact base linear parameter count (zero layer duplication!)
    out_bf16 = str(tmp_path / "exp_bf16")
    out_int4 = str(tmp_path / "exp_int4")
    export(str(base_dir), ckpt_path, out_bf16, out_int4, group=32, log=lambda _: None)

    base_param_count = sum(v.numel() for v in ck16.values())
    exp_shard = load_file(os.path.join(out_bf16, "model-00001-of-00001.safetensors"))
    exp_base_param_count = sum(v.numel() for v in exp_shard.values())
    assert exp_base_param_count == base_param_count, "Base parameter count must stay 100% identical (120B preserved)!"

    # Exported INT4 directory loads directly into Ling3Runtime with active Sandwich Loop (no separate --adapter needed)
    rt_exp = Ling3Runtime(out_int4, device="cpu", dtype=torch.float32, log=None)
    assert rt_exp.cfg.has_loop and rt_exp.model.loop_cfg == (1, 3, 3, 0.85)
    logits_exp = rt_exp._feed([4, 8, 12, 16])
    assert logits_exp.shape == (cfg4.vocab_size,) and torch.isfinite(logits_exp).all()
