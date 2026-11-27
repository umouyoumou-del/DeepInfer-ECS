"""MimiCat LoRA adapters for Ling-3.0: a trainer checkpoint -> a compact adapter, and loading either for serving.

The LoRA was trained on top of the **int4** base (dequantised experts), so the exact trained model is
``int4 base + LoRA``.  Merging the per-expert LoRA into BF16 and re-quantising to int4 rounds most of each rank-4
delta into quantisation noise, so the server applies it at runtime instead (:class:`~deepinfer.ling3.runtime.
Ling3Runtime` ``adapter=``): always-on targets (BF16 in the int4 release) are merged at load, routed-expert LoRA
runs next to the int4 experts.

  python -m deepinfer.ling3.adapter --ckpt runs/rp-v1/ckpt-369.pt --out adapters/mimicat-v1   # ~1 GB, no optimiser

Adapter directory: ``adapter.safetensors`` (``lora.<target>.a/b``, ``expert.<layer>.<ag|bg|au|bu|ad|bd>``, BF16)
and ``adapter_config.json`` (ranks, alphas, base model, provenance).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

EXPERT_NAMES = ("ag", "bg", "au", "bu", "ad", "bd")


def _from_ckpt(sd: dict) -> dict:
    lc = sd["lcfg"]
    return {"scale": lc["alpha"] / lc["rank"], "escale": lc["expert_alpha"] / max(lc["expert_rank"], 1),
            "lora": {k: (a, b) for k, (a, b) in sd["lora"].items()},
            "expert": {int(i): {n: d["p"][n] for n in EXPERT_NAMES} for i, d in sd.get("expert_lora", {}).items()},
            "config": {k: lc.get(k) for k in ("rank", "alpha", "expert_rank", "expert_alpha", "first_trained_layer")}}


def load_adapter(path: str) -> dict:
    """``{"scale", "escale", "lora": {target: (A [r, in], B [out, r])}, "expert": {layer: {name: [E, ...]}},
    "config"}`` from a trainer ``ckpt-*.pt`` or an adapter directory."""
    if os.path.isfile(path):
        try:
            sd = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except (RuntimeError, TypeError):
            sd = torch.load(path, map_location="cpu", weights_only=False)
        return _from_ckpt(sd)
    from safetensors.torch import load_file
    with open(os.path.join(path, "adapter_config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    ts = load_file(os.path.join(path, "adapter.safetensors"))
    lora, expert = {}, {}
    for k, t in ts.items():
        if k.startswith("lora."):
            name, ab = k[5:].rsplit(".", 1)
            pair = lora.setdefault(name, [None, None])
            pair[0 if ab == "a" else 1] = t
        elif k.startswith("expert."):
            _, layer, n = k.split(".")
            expert.setdefault(int(layer), {})[n] = t
    return {"scale": cfg["alpha"] / cfg["rank"], "escale": cfg["expert_alpha"] / max(cfg["expert_rank"], 1),
            "lora": {k: tuple(v) for k, v in lora.items()}, "expert": expert, "config": cfg}


def save_adapter(ckpt: str, out: str, dtype=torch.bfloat16, extra: dict | None = None) -> dict:
    from safetensors.torch import save_file
    ad = load_adapter(ckpt)
    ts = {}
    for name, (a, b) in ad["lora"].items():
        ts[f"lora.{name}.a"] = a.detach().to(dtype).contiguous()
        ts[f"lora.{name}.b"] = b.detach().to(dtype).contiguous()
    for layer, d in ad["expert"].items():
        for n, t in d.items():
            ts[f"expert.{layer}.{n}"] = t.detach().to(dtype).contiguous()
    os.makedirs(out, exist_ok=True)
    save_file(ts, os.path.join(out, "adapter.safetensors"), metadata={"format": "pt"})
    cfg = dict(ad["config"], base_model="inclusionAI/Ling-3.0-flash", base_license="MIT",
               base_weights="int4 (compressed-tensors, the official -int4 release)", name="MimiCat V1",
               license="MimiCat V1 Community License 1.0", source_checkpoint=os.path.basename(ckpt),
               created=time.strftime("%Y-%m-%d %H:%M:%S"), dtype=str(dtype).replace("torch.", ""),
               always_on_targets=len(ad["lora"]), expert_layers=sorted(ad["expert"]), **(extra or {}))
    with open(os.path.join(out, "adapter_config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1, ensure_ascii=False)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="trainer state (ckpt-*.pt)")
    ap.add_argument("--out", required=True, help="adapter directory to write")
    a = ap.parse_args()
    print(json.dumps(save_adapter(a.ckpt, a.out), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
