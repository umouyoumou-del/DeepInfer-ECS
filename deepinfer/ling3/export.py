"""Merge trained LoRA into the BF16 Ling-3.0 checkpoint, shard by shard, and optionally re-quantise the routed
experts into the compressed-tensors int4 layout of the official ``-int4`` release.

  python -m deepinfer.ling3.export --base <bf16 dir> --ckpt <trainer ckpt.pt> --out-bf16 <dir> [--out-int4 <dir>]

Merging into BF16 first matters: adding a LoRA delta to already-rounded int4 weights would round most of it
away, while quantising ``W + dW`` keeps the delta on average.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time

import torch
from safetensors.torch import load_file, save_file

from .int4 import quantize_int4

_EXPERT = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
_PAIR = {"gate_proj": ("ag", "bg"), "up_proj": ("au", "bu"), "down_proj": ("ad", "bd")}
META_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "chat_template.jinja", "configuration_bailing_moe_v3.py",
              "modeling_bailing_moe_v3.py")


def merge_tensor(name: str, w: torch.Tensor, lora: dict, elora: dict, scale: float, escale: float) -> tuple:
    """Return (merged bf16 tensor, kind) where kind is 'lora', 'expert' or None."""
    key = name[: -len(".weight")] if name.endswith(".weight") else None
    if key in lora:
        a, b = lora[key]
        return (w.float() + scale * (b.float() @ a.float())).to(w.dtype), "lora"
    m = _EXPERT.match(name)
    if m and int(m.group(1)) in elora:
        layer, e, proj = int(m.group(1)), int(m.group(2)), m.group(3)
        an, bn = _PAIR[proj]
        p = elora[layer]["p"]
        return (w.float() + escale * (p[bn][e].float() @ p[an][e].float())).to(w.dtype), "expert"
    return w, None


def export(base: str, ckpt: str, out_bf16: str | None, out_int4: str | None, group: int = 32, log=print) -> dict:
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    lc = sd["lcfg"]
    scale = lc["alpha"] / lc["rank"]
    escale = lc["expert_alpha"] / max(lc["expert_rank"], 1)
    lora = sd["lora"]
    elora = sd.get("expert_lora", {})
    elora = {int(k): v for k, v in elora.items()}
    index = json.load(open(os.path.join(base, "model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    for d in (out_bf16, out_int4):
        if d:
            os.makedirs(d, exist_ok=True)
    wm16, wm4 = {}, {}
    stats = {"lora": 0, "expert": 0, "tensors": 0}
    used = set()
    t0 = time.time()
    for si, fn in enumerate(shards):
        tensors = load_file(os.path.join(base, fn))
        merged, q4 = {}, {}
        for name, w in tensors.items():
            mw, kind = merge_tensor(name, w, lora, elora, scale, escale)
            stats["tensors"] += 1
            if kind:
                stats[kind] += 1
                used.add(name[: -len(".weight")] if kind == "lora" else None)
            merged[name] = mw.contiguous()
            if out_int4:
                if _EXPERT.match(name):
                    pk, sc = quantize_int4(mw, group)
                    base_name = name[: -len(".weight")]
                    q4[base_name + ".weight_packed"] = pk.contiguous()
                    q4[base_name + ".weight_scale"] = sc.contiguous()
                    q4[base_name + ".weight_shape"] = torch.tensor(list(mw.shape), dtype=torch.int64)
                else:
                    q4[name] = mw.contiguous()
        if out_bf16:
            save_file(merged, os.path.join(out_bf16, fn), metadata={"format": "pt"})
            wm16.update({n: fn for n in merged})
        if out_int4:
            save_file(q4, os.path.join(out_int4, fn), metadata={"format": "pt"})
            wm4.update({n: fn for n in q4})
        log(f"[export] {si + 1}/{len(shards)} {fn}: lora={stats['lora']} expert={stats['expert']} "
            f"({time.time() - t0:.0f} s)")
        del tensors, merged, q4
    missing = sorted(set(lora) - used)
    if missing:
        raise RuntimeError(f"{len(missing)} LoRA targets not found in the base, e.g. {missing[:3]}")
    loop_sd = sd.get("loop_params") or {}
    has_loop = bool(loop_sd) and int(lc.get("loop_max_r") or 1) > 1
    for d, wm in ((out_bf16, wm16), (out_int4, wm4)):
        if not d:
            continue
        if has_loop:
            loop_fn = "model-loop.safetensors"
            loop_tensors = {f"model.loop.{k}": v.detach().cpu().float().contiguous() for k, v in loop_sd.items()}
            save_file(loop_tensors, os.path.join(d, loop_fn), metadata={"format": "pt"})
            wm.update({n: loop_fn for n in loop_tensors})
        json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"),
                  indent=1)
        for f in META_FILES:
            src = os.path.join(base, f)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(d, f))
        if has_loop and os.path.isfile(os.path.join(d, "config.json")):
            cdict = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
            for k in ("loop_start", "loop_end", "loop_max_r", "loop_halt_threshold"):
                if k in lc and lc[k] is not None:
                    cdict[k] = lc[k]
            json.dump(cdict, open(os.path.join(d, "config.json"), "w", encoding="utf-8"), indent=2)
    for d in (out_bf16, out_int4):
        if d:
            write_model_card(d, base, ckpt, stats, lc, int4=d == out_int4)
    if out_int4:
        cfg = json.load(open(os.path.join(out_int4, "config.json")))
        cfg["quantization_config"] = {
            "quant_method": "compressed-tensors", "format": "pack-quantized",
            "config_groups": {"group_0": {"targets": ["Linear"], "weights": {
                "num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "dynamic": False,
                "observer": "minmax", "group_size": group}}},
            "ignore": ["re:.*lm_head.*", "re:.*self_attn.*", "re:.*attention.*",
                       "re:.*(mlp|shared_experts)\\.(gate|up|gate_up|down|eh)_proj.*",
                       "re:.*layers\\.\\d+\\.(gate|up|gate_up|down|eh)_proj.*"],
            "quantization_status": "compressed"}
        json.dump(cfg, open(os.path.join(out_int4, "config.json"), "w"), indent=2)
    return stats


MODEL_CARD = """# MimiCat V1

{quant}weights of **MimiCat V1**, a Chinese/English/Japanese roleplay and writing model.

- Base: `inclusionAI/Ling-3.0-flash` (MIT) — 124B total / 5.1B active, hybrid-linear MoE
- Adaptation: LoRA merged into the base (rank {rank}, alpha {alpha}; per-expert rank {erank}),
  {lora} always-on targets and {expert} routed-expert targets updated
- Trainer / runtime: DeepInfer-ECS (`deepinfer.ling3`)
- Served as `model: mimicat-v1`, `system_fingerprint: mimicat-v1`

## Licence

- Base model: MIT (inclusionAI/Ling-3.0-flash) — see the upstream model card.
- This derivative: MimiCat V1 Community License 1.0 (source-available; commercial API, hosted
  inference and paid model services require a separate commercial licence).
- Training data: mixed licences, recorded per record in the training corpus manifest. Some sources are
  share-alike (CC BY-SA) and some are copyleft code; attribution for ODC-BY/CC-BY sources belongs in
  NOTICE when these weights are redistributed.

## Intended use

Roleplay and creative writing in Chinese, English and Japanese; general chat. Coding and reasoning are
at base-model level — this stage did not target them.
"""


def write_model_card(out_dir: str, base: str, ckpt: str, stats: dict, lc: dict, int4: bool) -> None:
    text = MODEL_CARD.format(
        quant="int4 (compressed-tensors, routed experts) " if int4 else "BF16 ",
        rank=lc.get("rank"), alpha=lc.get("alpha"), erank=lc.get("expert_rank"),
        lora=stats.get("lora", 0), expert=stats.get("expert", 0))
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    json.dump({"name": "MimiCat V1", "base_model": "inclusionAI/Ling-3.0-flash", "base_license": "MIT",
               "lora_checkpoint": os.path.basename(ckpt), "merged_tensors": stats},
              open(os.path.join(out_dir, "mimicat_provenance.json"), "w"), indent=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="BF16 Ling-3.0 checkpoint directory")
    ap.add_argument("--ckpt", required=True, help="trainer state (ckpt-*.pt)")
    ap.add_argument("--out-bf16", default=None)
    ap.add_argument("--out-int4", default=None)
    ap.add_argument("--group", type=int, default=32)
    a = ap.parse_args()
    if not (a.out_bf16 or a.out_int4):
        ap.error("give --out-bf16 and/or --out-int4")
    print(export(a.base, a.ckpt, a.out_bf16, a.out_int4, a.group))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
