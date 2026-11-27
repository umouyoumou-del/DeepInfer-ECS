"""Which token ids does the model actually produce?  (sizing a reduced MTP draft vocabulary)

    python scripts/qwen35_token_stats.py MODEL.gguf --meta META_DIR [--out counts.npy]

Generates from a set of chat / role-play prompts with MaiBot-like sampling and
counts every token id among the sampler's candidates (prob > 0) and the emitted
tokens; prints how much of the emitted mass falls below id thresholds and
inside the top-N by observed frequency.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from deepinfer.qwen35.fast import FastQwen35, SamplingParams

SYSTEMS = ["你是群聊里的猫娘“小夜”，说话可爱，句尾常带“喵”。", "You are Nyx, a witty roleplay partner.",
           "你是一个温柔的学姐，回答简洁自然。", "你是一个说话很毒舌但心地善良的游戏角色。"]
USERS = ["今天下雨了不想上课", "给我讲个睡前故事", "你觉得原神和崩坏哪个好玩？", "帮我想一个周末的计划",
         "*opens the creaky door* Who's there?", "Tell me about the dragon that guards the mountain.",
         "我失恋了，好难过", "用一句话夸夸我", "群里的人都在聊什么呢？", "What's your favorite food and why?",
         "教我一个简单的做饭技巧", "你会不会觉得孤单？"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--out", default="/root/di_work/token_counts.npy")
    args = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.meta, "tokenizer.json"))
    rt = FastQwen35(args.model, max_ctx=4096, verbose=False)
    rt.capture()
    counts = np.zeros(rt.vocab, dtype=np.int64)
    emitted = []
    params = SamplingParams(temperature=0.7, top_k=40, top_p=0.95, min_p=0.05)
    for i, (sysm, user) in enumerate((s, u) for s in SYSTEMS for u in USERS[: 3 + (len(USERS) - 3) * (s == SYSTEMS[0])]):
        prompt = (f"<|im_start|>system\n{sysm}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ids = tok.encode(prompt, add_special_tokens=False).ids

        def on_token(t):
            cand = rt.sampler.tok[0].cpu().numpy()
            prob = rt.sampler.prob[0].cpu().numpy()
            counts[cand[(cand >= 0) & (prob > 0)]] += 1
            return None

        params.seed = 1000 + i
        out, _ = rt.generate(ids, params, max_new_tokens=args.n, stop_ids=[248046, 248044], on_token=on_token,
                             speculative=False)
        emitted += out
    em = np.array(emitted)
    np.save(args.out, counts)
    print(f"{len(em)} emitted tokens, {int((counts > 0).sum())} distinct candidate ids")
    for thr in (16384, 32768, 65536, 100000, 151643):
        print(f"  emitted ids < {thr:6d}: {np.mean(em < thr) * 100:5.1f}%")
    order = np.argsort(-counts)
    for n in (8192, 16384, 32768):
        keep = np.zeros(rt.vocab, dtype=bool)
        keep[order[:n]] = True
        print(f"  emitted ids inside top-{n} observed candidates: {keep[em].mean() * 100:5.1f}%")


if __name__ == "__main__":
    main()
