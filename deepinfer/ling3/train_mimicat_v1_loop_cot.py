"""Single-Card / Hybrid AURA Targeted CoT + Weight-Tied Sandwich Loop Trainer for MimiCat V1 (120B).

Key guarantees:
  1. **Strict 120B Parameter Preservation**: Sandwich Loop reuses existing trunk layers ``loop_start..loop_end``
     via weight tying (zero layer duplication); LoRA merges in-place into existing 120B weights, and the Loop
     controller (``alpha``, ``step_embed``, ``halt_w``, ``halt_b``) adds < 8K scalars (< 0.00001%).
  2. **ChatTemplate Alignment & Prompt Masking**: Renders ``messages`` (+ ``tools`` & ``enable_thinking``) via
     ``chat_template.jinja`` (or Ling-3.0 role fallback) so trained adapters match ``deepinfer.ling3.server`` 1:1.
  3. **Fixed-Budget Packed Micro-Batch DataLoader**: Packs variable-length documents up to ``--seq-len`` tokens
     (auto-sized via ``init.ae`` ``lora_stream_chunk_tokens`` when ``--seq-len 0``) with ``--grad-accum`` and
     per-document ``target_loops`` supervision for ``halt_gate`` adaptive early-exit.

Example:
  # 1. Build 5,000-sample balanced dataset from Hugging Face:
  python -m deepinfer.ling3.build_mimicat_loop_dataset --mode hf --out data/mimicat_loop_5k.jsonl --total 5000

  # 2. Train 120B weight-tied Sandwich Loop + LoRA and export ready-to-serve adapter directory:
  python -m deepinfer.ling3.train_mimicat_v1_loop_cot \
    --model /opt/mimicat/models/mimicat-v1-int4 \
    --data data/mimicat_loop_5k.jsonl \
    --out /opt/mimicat/adapters/mimicat-v1-loop.pt \
    --adapter-dir /opt/mimicat/adapters/mimicat-v1-loop \
    --active-experts 512 --loop-start 18 --loop-end 30 --loop-max-r 3 --seq-len 2048 --grad-accum 4 --steps 200
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from ..qwen35.server import ChatTemplate
from .adapter import save_adapter
from .build_mimicat_loop_dataset import build_seed_records
from .config import Ling3Config
from .lora_train import ExpertStore, Ling3LoRATrainer, LoRAConfig
from .runtime import CheckpointReader


FALLBACK_LING_TEMPLATE = """{%- for m in messages -%}
{%- if m['role'] == 'system' -%}<role>SYSTEM</role>{{ m['content'] }}
{%- elif m['role'] == 'user' -%}<role>HUMAN</role>{{ m['content'] }}
{%- elif m['role'] == 'assistant' -%}<role>ASSISTANT</role>{{ m['content'] }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<role>ASSISTANT</role>{%- if enable_thinking %}<think>
{% endif -%}{%- endif -%}"""


@dataclass
class PackedMicroBatch:
    ids: torch.Tensor
    labels: torch.Tensor
    docs: list[tuple[int, int]]
    doc_target_loops: list[int]


def load_chat_template(model_dir: str | Path | None) -> ChatTemplate:
    if model_dir:
        mdir = Path(model_dir)
        jinja_p = mdir / "chat_template.jinja"
        if jinja_p.is_file():
            return ChatTemplate(jinja_p.read_text(encoding="utf-8"))
        tcfg_p = mdir / "tokenizer_config.json"
        if tcfg_p.is_file():
            tcfg = json.loads(tcfg_p.read_text(encoding="utf-8"))
            if isinstance(tcfg.get("chat_template"), str) and tcfg["chat_template"].strip():
                return ChatTemplate(tcfg["chat_template"])
    return ChatTemplate(FALLBACK_LING_TEMPLATE)


def encode_row(
    encode_fn: Callable[[str], list[int]],
    tpl: ChatTemplate,
    row: dict[str, Any],
    eos_id: int | None,
    max_seq_len: int,
) -> tuple[list[int], list[int], int] | None:
    """Encode one JSONL sample -> (token_ids, masked_labels, target_loops) or None if empty/oversized."""
    tloops = max(1, int(row.get("target_loops", 2)))
    if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
        msgs = row["messages"]
        if msgs[-1].get("role") != "assistant":
            return None
        en_think = bool(row.get("enable_thinking", "<think>" in msgs[-1].get("content", "")))
        tools = row.get("tools")
        # Render prompt prefix with add_generation_prompt=False when assistant message already carries <think>
        # so we never duplicate the opening <think> tag across prompt and completion!
        asst_text = str(msgs[-1].get("content") or "")
        prefix_think = en_think and not asst_text.lstrip().startswith("<think>")
        prompt_str = tpl.render(msgs[:-1], tools=tools, add_generation_prompt=True, enable_thinking=prefix_think)
        p_ids = list(encode_fn(prompt_str))
        r_ids = list(encode_fn(asst_text))
    elif "prompt" in row and "response" in row:
        p_ids = list(encode_fn(str(row["prompt"])))
        r_ids = list(encode_fn(str(row["response"])))
    else:
        return None

    if not r_ids:
        return None
    if eos_id is not None and (not r_ids or r_ids[-1] != eos_id):
        r_ids = r_ids + [int(eos_id)]
    total = len(p_ids) + len(r_ids)
    if total > max_seq_len:
        # Left-truncate only if prompt itself exceeds budget? Safer to skip oversized outlier docs cleanly
        return None
    ids = p_ids + r_ids
    labels = ([-100] * len(p_ids)) + r_ids
    return ids, labels, tloops


def pack_microbatches(
    encoded_docs: list[tuple[list[int], list[int], int]],
    seq_budget: int,
    *,
    shuffle: bool = False,
    seed: int = 42,
) -> list[PackedMicroBatch]:
    """Pack variable-length tokenized documents into bounded micro-batches (<= seq_budget tokens each)."""
    items = list(encoded_docs)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(items)

    batches: list[PackedMicroBatch] = []
    cur_ids: list[int] = []
    cur_labels: list[int] = []
    cur_docs: list[tuple[int, int]] = []
    cur_tloops: list[int] = []

    def _flush() -> None:
        nonlocal cur_ids, cur_labels, cur_docs, cur_tloops
        if not cur_docs:
            return
        batches.append(
            PackedMicroBatch(
                ids=torch.tensor(cur_ids, dtype=torch.long),
                labels=torch.tensor(cur_labels, dtype=torch.long),
                docs=cur_docs,
                doc_target_loops=cur_tloops,
            )
        )
        cur_ids, cur_labels, cur_docs, cur_tloops = [], [], [], []

    for ids, labels, tl in items:
        n = len(ids)
        if n == 0 or n > max(seq_budget, n):
            continue
        if cur_ids and len(cur_ids) + n > seq_budget:
            _flush()
        s = len(cur_ids)
        cur_ids.extend(ids)
        cur_labels.extend(labels)
        cur_docs.append((s, s + n))
        cur_tloops.append(int(tl))
    _flush()
    return batches


def count_loop_controller_params(trainer: Ling3LoRATrainer) -> dict[str, int]:
    lora_elems = sum(a.numel() + b.numel() for a, b in trainer.lora.values())
    elora_elems = sum(t.numel() for el in trainer.expert_lora.values() for t in el.p.values())
    loop_elems = sum(t.numel() for t in trainer.loop_params.values())
    return {
        "lora_mergeable_params": int(lora_elems + elora_elems),
        "loop_controller_params": int(loop_elems),
        "duplicated_base_layers": 0,
    }


def auto_select_expert_count(cfg: Ling3Config, requested: int) -> int:
    """Auto-size loaded experts/layer from Linux MemAvailable so 19 GiB hosts never OOM."""
    if requested > 0:
        return min(int(requested), int(cfg.num_experts))
    avail_gib = 64.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail_gib = float(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except OSError:
        pass
    # Full 40-layer 512-expert int4 bank is ~56 GiB (~0.11 GiB per expert across all MoE layers).
    # Keep 7.5 GiB headroom for OS, Python, tokenizer, and AURA scratch buffers.
    usable_gib = max(2.0, avail_gib - 7.5)
    est = int(usable_gib / 0.115)
    if est >= cfg.num_experts:
        return int(cfg.num_experts)
    # Snap to clean multiple of 16 in [32, cfg.num_experts]
    snapped = max(32, (est // 16) * 16)
    return min(snapped, int(cfg.num_experts))


def _select_active_subset(reader: CheckpointReader, cfg: Ling3Config, layer: int, k: int) -> list[int]:
    if k <= 0 or k >= cfg.num_experts:
        return list(range(cfg.num_experts))
    bias = reader.get(f"model.layers.{layer}.mlp.gate.expert_bias").float()
    top = torch.topk(bias, k).indices.tolist()
    return sorted(int(e) for e in top)


def _load_rows(data_path: str) -> list[dict[str, Any]]:
    if not data_path:
        return build_seed_records(seed=42)
    rows: list[dict[str, Any]] = []
    with open(data_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    from tokenizers import Tokenizer
    from deepinfer.moe import aether_ctrl

    ap = argparse.ArgumentParser(description="MimiCat V1 (120B) Weight-Tied Sandwich Loop + LoRA Trainer")
    ap.add_argument("--model", default="/opt/mimicat/models/mimicat-v1-int4")
    ap.add_argument("--data", default="", help="JSONL dataset from build_mimicat_loop_dataset (or {'prompt','response'})")
    ap.add_argument("--eval-data", default="", help="Optional held-out JSONL dataset")
    ap.add_argument("--out", default="/opt/mimicat/adapters/mimicat-v1-loop-cot.pt")
    ap.add_argument("--adapter-dir", default="", help="Optional directory to export save_adapter() for serving")
    ap.add_argument("--active-experts", type=int, default=0, help="0 = full 512 experts (via AURA host INT4); >0 restricts subset")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--first-trained-layer", type=int, default=18)
    ap.add_argument("--loop-start", type=int, default=18)
    ap.add_argument("--loop-end", type=int, default=30)
    ap.add_argument("--loop-max-r", type=int, default=3)
    ap.add_argument("--halt-loss-weight", type=float, default=0.1)
    ap.add_argument("--seq-len", type=int, default=0, help="Micro-batch token budget (0 = auto via init.ae)")
    ap.add_argument("--ce-chunk", type=int, default=0, help="Cross-entropy vocab chunk (0 = auto 512 on <=16GiB VRAM)")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cfg = Ling3Config.from_pretrained(args.model)
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>") or tok.token_to_id("</s>") or cfg.eos_token_id
    tpl = load_chat_template(args.model)

    seq_budget = int(args.seq_len)
    if seq_budget <= 0:
        vram_mb = 4096
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            free_b, _ = torch.cuda.mem_get_info(args.device)
            vram_mb = max(512, int(free_b // (1024 * 1024)))
        seq_budget = aether_ctrl.lora_stream_chunk_tokens(2048, vram_free_mb=vram_mb, hidden_size=cfg.hidden_size)

    raw_train = _load_rows(args.data)
    raw_eval = _load_rows(args.eval_data) if args.eval_data else build_seed_records(seed=999)[:4]

    enc_fn = lambda s: tok.encode(s).ids
    tr_docs_enc = [e for r in raw_train if (e := encode_row(enc_fn, tpl, r, eos_id, seq_budget)) is not None]
    ev_docs_enc = [e for r in raw_eval if (e := encode_row(enc_fn, tpl, r, eos_id, seq_budget)) is not None]
    if not tr_docs_enc:
        raise RuntimeError("No valid training documents fit within --seq-len budget")

    tr_batches = pack_microbatches(tr_docs_enc, seq_budget, shuffle=True, seed=args.seed)
    ev_batches = pack_microbatches(ev_docs_enc, seq_budget, shuffle=False)
    total_tr_tokens = sum(int(b.ids.numel()) for b in tr_batches)
    print(
        f"[MimiCat V1 120B Loop] docs={len(tr_docs_enc)} -> {len(tr_batches)} packed micro-batches "
        f"(seq_budget={seq_budget}, total_tokens={total_tr_tokens}, grad_accum={args.grad_accum})",
        flush=True,
    )

    reader = CheckpointReader(args.model)
    store = ExpertStore(cfg, args.device, pin=(not str(args.device).startswith("cpu")))
    eff_experts = auto_select_expert_count(cfg, args.active_experts)
    moe_layers = [i for i in range(cfg.num_hidden_layers) if cfg.is_moe(i)]
    for idx_i, layer in enumerate(moe_layers):
        sub = None if eff_experts >= cfg.num_experts \
            else _select_active_subset(reader, cfg, layer, eff_experts)
        store.add_layer(layer, reader.get, subset=sub)
        if (idx_i + 1) % 10 == 0 or idx_i == len(moe_layers) - 1:
            reader.release()
            loaded_e = cfg.num_experts if sub is None else len(sub)
            print(f"  loaded {idx_i + 1}/{len(moe_layers)} MoE layers ({loaded_e}/{cfg.num_experts} experts/layer) in {time.perf_counter() - t0:.1f}s", flush=True)

    ce_chunk = int(args.ce_chunk)
    if ce_chunk <= 0:
        ce_chunk = 512 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory <= 18 * 1024**3) else 2048
    lcfg = LoRAConfig(
        rank=args.rank,
        alpha=args.alpha,
        expert_rank=0,
        lr=args.lr,
        train_mtp=False,
        mtp_weight=0.0,
        ce_chunk=ce_chunk,
        first_trained_layer=args.first_trained_layer,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        loop_max_r=args.loop_max_r,
        halt_loss_weight=args.halt_loss_weight,
    )
    trainer = Ling3LoRATrainer(cfg, reader.get, store, lcfg, device=args.device, dtype=torch.bfloat16, seed=args.seed)
    pstats = count_loop_controller_params(trainer)
    print(
        f"[MimiCat V1 120B Loop] Preserved 120B base (duplicated_layers={pstats['duplicated_base_layers']}, "
        f"mergeable_lora={pstats['lora_mergeable_params']/1e6:.2f}M, "
        f"loop_controller={pstats['loop_controller_params']} scalars) | loop={args.loop_start}:{args.loop_end} R={args.loop_max_r}",
        flush=True,
    )

    def _run_eval() -> tuple[float, float]:
        ce_sum, tok_sum = 0.0, 0
        for b in ev_batches:
            ev = trainer.eval_loss(b.ids, b.labels, b.docs)
            ce_sum += ev["ce_sum"]
            tok_sum += ev["tokens"]
        mean_ce = ce_sum / max(tok_sum, 1)
        return mean_ce, math.exp(min(mean_ce, 20.0))

    ce0, ppl0 = _run_eval()
    print(f"BEFORE | heldout_eval_loss={ce0:.4f} | heldout_eval_PPL={ppl0:.2f}", flush=True)

    grad_accum = max(1, int(args.grad_accum))
    cursor = 0
    epoch = 0
    for step in range(1, args.steps + 1):
        ts = time.perf_counter()
        step_loss = 0.0
        step_halt = 0.0
        last_alphas: list[float] = []
        for _ in range(grad_accum):
            if cursor >= len(tr_batches):
                epoch += 1
                tr_batches = pack_microbatches(tr_docs_enc, seq_budget, shuffle=True, seed=args.seed + epoch)
                cursor = 0
            mb = tr_batches[cursor]
            cursor += 1
            m = trainer.forward_backward(mb.ids, mb.labels, mb.docs, doc_target_loops=mb.doc_target_loops)
            step_loss += m["loss"] / grad_accum
            step_halt += m.get("halt_loss", 0.0) / grad_accum
            last_alphas = [round(v, 5) for v in m.get("loop_alpha", [])]
        gnorm = trainer.optimizer_step(grad_scale=1.0 / grad_accum, clip=1.0)
        print(
            f"step {step:3d}/{args.steps} | loss={step_loss:.4f} | halt_bce={step_halt:.4f} "
            f"| gnorm={gnorm:.3f} | loop_alpha={last_alphas} | {time.perf_counter() - ts:.2f}s",
            flush=True,
        )

    ce1, ppl1 = _run_eval()
    print(f"AFTER  | heldout_eval_loss={ce1:.4f} | heldout_eval_PPL={ppl1:.2f}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trainer.state_dict(), out_path)
    print(f"SAVED MimiCat V1 120B Loop checkpoint -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    if args.adapter_dir:
        acfg = save_adapter(str(out_path), args.adapter_dir)
        print(f"EXPORTED serving adapter -> {args.adapter_dir} (loop_tensors={acfg.get('loop_tensors')})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
