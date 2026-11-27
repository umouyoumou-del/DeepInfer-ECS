"""How often would the MTP (nextn) draft be accepted?  Teacher-forced measurement.

    python scripts/qwen35_mtp_accept.py MODEL.gguf --meta META_DIR [--n 160]

For each prompt the fast path generates n tokens greedily; the sequence is then
run through the trunk again (prefill path) and the MTP block predicts token i+2
from (h_i, token i+1).  Reports greedy acceptance and the expected acceptance
under sampling (temperature/top-k/top-p/min-p as MaiBot sends them).
"""

from __future__ import annotations

import argparse
import os

import torch

from deepinfer.qwen35.fast import FastQwen35, SamplingParams

PROMPTS = [
    "<|im_start|>system\n你是群聊里的猫娘角色，说话可爱，喜欢在句尾加“喵”。<|im_end|>\n<|im_start|>user\n"
    "今天下雨了，我不想去上课，你怎么看？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>user\n请详细解释一下为什么天空是蓝色的，并举一个生活中的例子。<|im_end|>\n<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n",
    "<|im_start|>system\nYou are Nyx, a witty roleplay partner.<|im_end|>\n<|im_start|>user\nDescribe the tavern "
    "we just walked into.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
]


def processed_probs(logits: torch.Tensor, temperature: float, top_k: int, top_p: float, min_p: float) -> torch.Tensor:
    """llama.cpp chain top_k -> top_p -> min_p -> temperature, returns dense probs [V]."""
    vals, idx = torch.topk(logits, top_k)
    p1 = torch.softmax(vals, -1)
    keep = int(((torch.cumsum(p1, -1) - p1) < top_p).sum())
    keep = max(1, keep)
    m = int((p1[:keep] >= min_p * p1[0]).sum())
    keep = max(1, m)
    p = torch.softmax(vals[:keep] / temperature, -1)
    out = torch.zeros_like(logits)
    out[idx[:keep]] = p
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--draft-vocab", default=None, help=".npy of draft ids: also report acceptance with it")
    args = ap.parse_args()
    import numpy as np

    sub = None
    if args.draft_vocab:
        sub = torch.from_numpy(np.load(args.draft_vocab).astype(np.int64))
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.meta, "tokenizer.json"))
    rt = FastQwen35(args.model, max_ctx=4096, verbose=False, draft_vocab=None)
    if sub is not None:
        sub = sub.to(rt.device)
    rt.capture()
    stop = [248046, 248044]
    totals = {True: [0, 0, 0.0], False: [0, 0, 0.0], "sub": [0, 0, 0.0]}
    for prompt in PROMPTS:
        ids = tok.encode(prompt, add_special_tokens=False).ids
        out, _ = rt.generate(ids, SamplingParams(temperature=0.0, top_k=1), max_new_tokens=args.n, stop_ids=stop)
        seq = torch.tensor(ids + out, dtype=torch.int64, device=rt.device)
        L, P = seq.numel(), len(ids)
        with torch.no_grad():
            rt.reset()
            x = rt._prefill_chunk(seq, 0)                          # trunk output, all positions
            main_logits = rt.head_logits(
                x[P - 1:] * torch.rsqrt(x[P - 1:].pow(2).mean(-1, keepdim=True) + rt.cfg.rms_eps) * rt.out_norm)
            greedy_ok = int((main_logits[:-1].argmax(-1) == seq[P:]).sum())
            for post in ((True, False, "sub") if sub is not None else (True, False)):
                hm = rt._prefill_mtp(x[:-1], seq[1:], 0, post_norm=post is not False)  # predicts token i+2
                lg = rt.head_logits(hm[P - 2:L - 2])
                d = sub[lg[:, sub].argmax(-1)] if post == "sub" else lg.argmax(-1)    # drafts for P..L-1
                hit = int((d == seq[P:L]).sum())
                # expected acceptance when sampling: p_main(draft) at the same position
                exp = 0.0
                for j in range(P, L):
                    probs = processed_probs(main_logits[j - P], 0.4, 40, 0.95, 0.05)
                    exp += float(probs[d[j - P]])
                totals[post][0] += hit
                totals[post][1] += L - P
                totals[post][2] += exp
                label = "draft-vocab" if post == "sub" else ("post" if post else "pre") + "-norm hidden"
                print(f"prompt {P} tok, gen {L - P}: mtp({label}) greedy accept "
                      f"{hit / (L - P):.3f}, expected sampled accept {exp / (L - P):.3f}  "
                      f"(trunk re-run matches decode on {greedy_ok}/{L - P - 1})", flush=True)
    for post, (hit, n, exp) in totals.items():
        if n:
            label = "draft-vocab" if post == "sub" else ("post" if post else "pre") + "-norm"
            print(f"TOTAL {label}: greedy {hit / n:.3f}, sampled(T=0.4) {exp / n:.3f} over {n}")


if __name__ == "__main__":
    main()
