"""Single-A2 Targeted CoT + Zero-Init Sandwich Loop LoRA Repair Trainer for MimiCat V1.

Fits comfortably inside 19 GiB host RAM + 10.5 GiB free NVIDIA A2 VRAM by:
  1. Loading only the top-K active routed experts per MoE layer (restricted-expert parity with fast30).
  2. Freezing the 125B int4 base weights and training Attention + Shared Expert LoRA +
     Zero-Init Sandwich Loop Adapter (alpha, step_embed, halt_gate) on the upper layers.
  3. Preserving model version strictly as ``MimiCat V1``.

Example:
  python -m deepinfer.ling3.train_mimicat_v1_loop_cot \
    --model /opt/mimicat/models/mimicat-v1-int4 \
    --out /opt/mimicat/adapters/mimicat-v1-loop-cot.pt \
    --active-experts 32 --loop-start 20 --loop-end 32 --loop-max-r 2 --steps 10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .config import Ling3Config
from .lora_train import ExpertStore, Ling3LoRATrainer, LoRAConfig
from .runtime import CheckpointReader


BUILTIN_COT_TRAIN: list[tuple[str, str]] = [
    (
        "User: A store has 24 apples. It sells 9 and receives 15 more. How many apples now?\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. Start with 24 apples.\n2. After selling 9: 24 - 9 = 15 apples.\n"
        "3. After receiving 15 more: 15 + 15 = 30 apples.\nFinal Answer: 30",
    ),
    (
        "User: If 3x + 7 = 28, what is x?\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. Subtract 7 from both sides: 3x = 28 - 7 = 21.\n"
        "2. Divide both sides by 3: x = 21 / 3 = 7.\nFinal Answer: 7",
    ),
    (
        "User: A train travels at 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. Total distance?\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. First leg: 60 * 2.5 = 150 km.\n"
        "2. Second leg: 80 * 1.5 = 120 km.\n3. Total: 150 + 120 = 270 km.\nFinal Answer: 270",
    ),
    (
        "User: What is 17 * 23?\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. Split 23 = 20 + 3.\n2. 17 * 20 = 340 and 17 * 3 = 51.\n"
        "3. Sum: 340 + 51 = 391.\nFinal Answer: 391",
    ),
    (
        "User: All bloons are zigs. All zigs are tark. Are all bloons tark? Answer Yes or No.\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. Every bloon is a zig.\n2. Every zig is a tark.\n"
        "3. By transitivity, every bloon is a tark.\nFinal Answer: Yes",
    ),
    (
        "User: What does Python print for `print(sum(i*i for i in range(1, 5)))`?\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. range(1, 5) produces 1, 2, 3, 4.\n"
        "2. Squares are 1, 4, 9, 16.\n3. Sum: 1 + 4 + 9 + 16 = 30.\nFinal Answer: 30",
    ),
    (
        "User: What does Python print for `a = [1, 2, 3]; a.append(a[0] + a[-1]); print(a[-1] * 2)`?\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. Initially a = [1, 2, 3], so a[0] = 1 and a[-1] = 3.\n"
        "2. a.append(1 + 3) appends 4, so a[-1] is now 4.\n3. a[-1] * 2 = 8.\nFinal Answer: 8",
    ),
    (
        "User: 角色设定：你是冷静严谨的侦探林默。请根据线索判断谁拿走了钥匙：甲说自己一直在书房，乙看到丙离开过走廊，只有走廊通向钥匙柜。\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. 保持林默冷静严谨的人设，只基于已给事实推理。\n"
        "2. 只有走廊通向钥匙柜，而乙目击丙离开走廊，丙具备接触钥匙柜的条件。\nFinal Answer: 丙",
    ),
]

BUILTIN_COT_EVAL: list[tuple[str, str]] = [
    (
        "User: A shop has 35 books. It sells 12 and buys 19 more. How many books now?\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. 35 - 12 = 23 books.\n2. 23 + 19 = 42 books.\nFinal Answer: 42",
    ),
    (
        "User: If 4x - 5 = 27, what is x?\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. Add 5 to both sides: 4x = 32.\n2. Divide by 4: x = 8.\nFinal Answer: 8",
    ),
    (
        "User: What does Python print for `print(sum(i for i in range(1, 7) if i % 2 == 0))`?\n"
        "Think step by step, then end with 'Final Answer: <answer>'.\nAssistant: ",
        "Let's think step by step.\n1. Even numbers in range(1, 7) are 2, 4, 6.\n"
        "2. Sum: 2 + 4 + 6 = 12.\nFinal Answer: 12",
    ),
]


def _pack_samples(
    tok: Tokenizer, samples: list[tuple[str, str]], eos_id: int | None
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    all_ids: list[int] = []
    all_labels: list[int] = []
    docs: list[tuple[int, int]] = []
    for prompt, response in samples:
        p_ids = tok.encode(prompt).ids
        r_ids = tok.encode(response).ids
        if eos_id is not None:
            r_ids = r_ids + [eos_id]
        s = len(all_ids)
        all_ids.extend(p_ids)
        all_ids.extend(r_ids)
        all_labels.extend([-100] * len(p_ids))
        all_labels.extend(r_ids)
        docs.append((s, len(all_ids)))
    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(all_labels, dtype=torch.long),
        docs,
    )


def _select_active_subset(reader: CheckpointReader, cfg: Ling3Config, layer: int, k: int) -> list[int]:
    if k >= cfg.num_experts:
        return list(range(cfg.num_experts))
    bias = reader.get(f"model.layers.{layer}.mlp.gate.expert_bias").float()
    top = torch.topk(bias, k).indices.tolist()
    return sorted(int(e) for e in top)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MimiCat V1 Targeted CoT + Loop LoRA Repair Trainer")
    ap.add_argument("--model", default="/opt/mimicat/models/mimicat-v1-int4")
    ap.add_argument("--data", default="", help="Optional JSONL path with {'prompt','response'} rows")
    ap.add_argument("--out", default="/opt/mimicat/adapters/mimicat-v1-loop-cot.pt")
    ap.add_argument("--active-experts", type=int, default=32, help="Top-K experts/layer loaded (fits 19 GiB RAM)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--first-trained-layer", type=int, default=20)
    ap.add_argument("--loop-start", type=int, default=20)
    ap.add_argument("--loop-end", type=int, default=32)
    ap.add_argument("--loop-max-r", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cfg = Ling3Config.from_pretrained(args.model)
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>") or tok.token_to_id("</s>")

    train_samples = BUILTIN_COT_TRAIN
    if args.data:
        train_samples = []
        with open(args.data, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    train_samples.append((row["prompt"], row["response"]))

    tr_ids, tr_labels, tr_docs = _pack_samples(tok, train_samples, eos_id)
    ev_ids, ev_labels, ev_docs = _pack_samples(tok, BUILTIN_COT_EVAL, eos_id)
    print(f"[MimiCat V1 Loop-CoT] train_tokens={tr_ids.numel()} ({len(tr_docs)} docs), eval_tokens={ev_ids.numel()}", flush=True)

    reader = CheckpointReader(args.model)
    store = ExpertStore(cfg, args.device, pin=False)
    moe_layers = [i for i in range(cfg.num_hidden_layers) if cfg.is_moe(i)]
    for idx_i, layer in enumerate(moe_layers):
        sub = _select_active_subset(reader, cfg, layer, args.active_experts)
        store.add_layer(layer, reader.get, subset=sub)
        if (idx_i + 1) % 10 == 0 or idx_i == len(moe_layers) - 1:
            reader.release()
            print(f"  loaded {idx_i + 1}/{len(moe_layers)} MoE layers ({args.active_experts}/{cfg.num_experts} experts/layer) in {time.perf_counter() - t0:.1f}s", flush=True)

    lcfg = LoRAConfig(
        rank=args.rank,
        alpha=args.alpha,
        expert_rank=0,
        lr=args.lr,
        train_mtp=False,
        mtp_weight=0.0,
        first_trained_layer=args.first_trained_layer,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        loop_max_r=args.loop_max_r,
    )
    trainer = Ling3LoRATrainer(cfg, reader.get, store, lcfg, device=args.device, dtype=torch.bfloat16, seed=42)
    print(f"[MimiCat V1 Loop-CoT] Trainer ready in {time.perf_counter() - t0:.1f}s | loop={args.loop_start}:{args.loop_end} R={args.loop_max_r}", flush=True)

    ev0 = trainer.eval_loss(ev_ids, ev_labels, ev_docs)
    ppl0 = math.exp(min(ev0["ce_sum"] / max(ev0["tokens"], 1), 20.0))
    print(f"BEFORE REPAIR | heldout_eval_loss={ev0['ce_sum']/max(ev0['tokens'],1):.4f} | heldout_eval_PPL={ppl0:.2f}", flush=True)

    for step in range(1, args.steps + 1):
        ts = time.perf_counter()
        m = trainer.forward_backward(tr_ids, tr_labels, tr_docs)
        gnorm = trainer.optimizer_step(clip=1.0)
        alphas = [round(v, 5) for v in m.get("loop_alpha", [])]
        print(
            f"step {step:2d}/{args.steps} | train_loss={m['loss']:.4f} | gnorm={gnorm:.3f} | loop_alpha={alphas} | {time.perf_counter() - ts:.2f}s",
            flush=True,
        )

    ev1 = trainer.eval_loss(ev_ids, ev_labels, ev_docs)
    ppl1 = math.exp(min(ev1["ce_sum"] / max(ev1["tokens"], 1), 20.0))
    peak_gib = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"AFTER  REPAIR | heldout_eval_loss={ev1['ce_sum']/max(ev1['tokens'],1):.4f} | heldout_eval_PPL={ppl1:.2f} | peak_vram={peak_gib:.2f} GiB", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trainer.state_dict(), out_path)
    print(f"SAVED MimiCat V1 Loop-CoT adapter -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
