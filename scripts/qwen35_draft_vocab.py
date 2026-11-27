"""Build the reduced MTP draft vocabulary from the model's own sampling candidates.

    python scripts/qwen35_draft_vocab.py MODEL.gguf --meta META_DIR --out deepinfer/qwen35/qwen35_draft_vocab.npy

Generates from varied chat / role-play / QA / code prompts (MaiBot-like
sampling), counts every candidate the sampler keeps, takes the most frequent
ids and fills up to --size with the lowest BPE ids (merge order ~ frequency).
Waits for the GPU to cool between prompts (passively cooled A2).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time

import numpy as np

from deepinfer.qwen35.fast import FastQwen35, SamplingParams

SYSTEMS = [
    "你是群聊里的猫娘“小夜”，说话可爱，句尾常带“喵”。", "You are Nyx, a witty roleplay partner. Stay in character.",
    "你是一个温柔的学姐，回答简洁自然。", "你是一个说话毒舌但心地善良的游戏角色。", "You are a helpful assistant.",
    "你是一个乐于助人的助手，回答要准确。",
]
USERS = [
    "今天下雨了不想上课", "给我讲个睡前故事", "你觉得原神和崩坏哪个好玩？", "帮我想一个周末的计划", "我失恋了，好难过",
    "用一句话夸夸我", "群里的人都在聊什么呢？", "教我一个简单的做饭技巧", "你会不会觉得孤单？", "明天要考试了怎么办",
    "*opens the creaky door* Who's there?", "Tell me about the dragon that guards the mountain.",
    "What's your favorite food and why?", "Write a short poem about the sea.", "Explain recursion simply.",
    "用 Python 写一个快速排序", "解释一下为什么天空是蓝色的", "1+2+...+100 等于多少？怎么算的？",
    "推荐几本适合高中生的书", "帮我写一段请假的消息给老师", "说一个冷笑话", "如果你有超能力，你想要什么？",
]


def gpu_temp() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--size", type=int, default=32768)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cool", type=int, default=76)
    args = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.meta, "tokenizer.json"))
    rt = FastQwen35(args.model, max_ctx=4096, verbose=False, draft_vocab=None)
    rt.capture()
    counts = np.zeros(rt.vocab, dtype=np.int64)
    emitted = 0
    pairs = [(s, u) for i, s in enumerate(SYSTEMS) for u in USERS[i::2]]
    for i, (sysm, user) in enumerate(pairs):
        while gpu_temp() > args.cool:
            time.sleep(3)
        prompt = (f"<|im_start|>system\n{sysm}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ids = tok.encode(prompt, add_special_tokens=False).ids

        def on_token(t):
            cand = rt.sampler.tok[0].cpu().numpy()
            prob = rt.sampler.prob[0].cpu().numpy()
            counts[cand[(cand >= 0) & (prob > 0)]] += 1
            return None

        temp = (0.4, 0.7, 1.0)[i % 3]
        out, _ = rt.generate(ids, SamplingParams(temperature=temp, top_k=40, top_p=0.95, min_p=0.05, seed=77 + i),
                             max_new_tokens=args.n, stop_ids=[248046, 248044], on_token=on_token, speculative=False)
        emitted += len(out)
    seen = np.argsort(-counts)
    seen = seen[counts[seen] > 0]
    chosen = list(seen[: args.size])
    have = set(int(t) for t in chosen)
    for t in range(rt.vocab):
        if len(chosen) >= args.size:
            break
        if t not in have:
            chosen.append(t)
    vocab = np.array(sorted(int(t) for t in chosen), dtype=np.int32)
    np.save(args.out, vocab)
    print(f"{len(pairs)} prompts, {emitted} tokens, {len(seen)} distinct candidates -> draft vocab {len(vocab)} "
          f"ids saved to {args.out}")


if __name__ == "__main__":
    main()
