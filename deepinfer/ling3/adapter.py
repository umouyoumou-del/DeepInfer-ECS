"""MimiCat LoRA + Sandwich Loop adapters for Ling-3.0 / MimiCat V1 (120B parameter-preserving).

Always-on LoRA targets merge directly into existing base weights at load; routed-expert LoRA runs alongside
the int4 experts; and optional Sandwich Loop controller tensors (``alpha``, ``step_embed``, ``halt_w``, ``halt_b``)
reuse trunk layers ``loop_start..loop_end`` via weight tying so total model parameters remain strictly 120B.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

EXPERT_NAMES = ("ag", "bg", "au", "bu", "ad", "bd")
LOOP_CFG_KEYS = ("loop_start", "loop_end", "loop_max_r", "loop_halt_threshold")


def _from_ckpt(sd: dict) -> dict:
    lc = sd["lcfg"]
    cfg = {k: lc.get(k) for k in ("rank", "alpha", "expert_rank", "expert_alpha", "first_trained_layer", *LOOP_CFG_KEYS)}
    loop = {k: t.detach().cpu().float() for k, t in sd.get("loop_params", {}).items()}
    return {
        "scale": lc["alpha"] / lc["rank"],
        "escale": lc["expert_alpha"] / max(lc["expert_rank"], 1),
        "lora": {k: (a, b) for k, (a, b) in sd["lora"].items()},
        "expert": {int(i): {n: d["p"][n] for n in EXPERT_NAMES} for i, d in sd.get("expert_lora", {}).items()},
        "loop": loop,
        "config": cfg,
    }


def load_adapter(path: str) -> dict:
    """Load trainer ``ckpt-*.pt`` or exported adapter directory (including Sandwich Loop controller if present)."""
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
    lora, expert, loop = {}, {}, {}
    for k, t in ts.items():
        if k.startswith("lora."):
            name, ab = k[5:].rsplit(".", 1)
            pair = lora.setdefault(name, [None, None])
            pair[0 if ab == "a" else 1] = t
        elif k.startswith("expert."):
            _, layer, n = k.split(".")
            expert.setdefault(int(layer), {})[n] = t
        elif k.startswith("loop."):
            loop[k[5:]] = t.float()
    return {
        "scale": cfg["alpha"] / cfg["rank"],
        "escale": cfg["expert_alpha"] / max(cfg["expert_rank"], 1),
        "lora": {k: tuple(v) for k, v in lora.items()},
        "expert": expert,
        "loop": loop,
        "config": cfg,
    }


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
    for k, t in ad.get("loop", {}).items():
        ts[f"loop.{k}"] = t.detach().to(torch.float32).contiguous()
    os.makedirs(out, exist_ok=True)
    save_file(ts, os.path.join(out, "adapter.safetensors"), metadata={"format": "pt"})
    cfg = dict(
        ad["config"],
        base_model="inclusionAI/Ling-3.0-flash",
        base_license="MIT",
        base_weights="int4 (compressed-tensors, the official -int4 release)",
        name="MimiCat V1",
        parameter_scale="120B (weight-tied Sandwich Loop, zero layer duplication)",
        license="MimiCat V1 Community License 1.0",
        source_checkpoint=os.path.basename(ckpt),
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        dtype=str(dtype).replace("torch.", ""),
        always_on_targets=len(ad["lora"]),
        expert_layers=sorted(ad["expert"]),
        loop_tensors=sorted(ad.get("loop", {})),
        **(extra or {}),
    )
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
