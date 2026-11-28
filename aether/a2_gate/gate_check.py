"""VRAM-aware draft gate check for deepinfer.qwen35.fast (one phase per process; compare with gate_compare.py).

  python gate_check.py PHASE MODEL META --out OUT.json [--hog MIB] [--n 32] [--ctx 4096]

PHASE: auto | off | on   (-> enable_draft="auto" / False / True); --hog allocates MIB of VRAM before loading,
to make the auto gate see a real shortage.  For every prompt and sampling setting the same request runs with
speculative=False and speculative=True; tokens, speed and the gate decision go to OUT.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time

PROMPTS = [
    "<|im_start|>user\n用一句话介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a haiku about autumn rain."
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>system\n你是群聊里的猫娘角色，说话可爱，喜欢在句尾加“喵”。<|im_end|>\n<|im_start|>user\n"
    "今天下雨了，我不想去上课，你怎么看？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>user\nWrite a Python function that returns the n-th Fibonacci number iteratively, with a docstring."
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
]
STOP = [248046, 248044]


def gpu_temp() -> int:
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()[0])
    except Exception:
        return 0


def cool(limit: int = 74) -> None:
    while gpu_temp() > limit:
        time.sleep(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["auto", "off", "on", "orig"])
    ap.add_argument("model")
    ap.add_argument("meta")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hog", type=int, default=0)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=4096)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import torch
    from tokenizers import Tokenizer

    from deepinfer.qwen35.fast import FastQwen35, SamplingParams

    hog = torch.empty(args.hog << 20, dtype=torch.uint8, device="cuda:0") if args.hog else None
    mode = {"auto": "auto", "off": False, "on": True, "orig": None}[args.phase]
    tok = Tokenizer.from_file(os.path.join(args.meta, "tokenizer.json"))
    t0 = time.time()
    kw = {} if args.phase == "orig" else {"enable_draft": mode}     # orig: the unmodified constructor
    rt = FastQwen35(args.model, max_ctx=args.ctx, prefill_chunk=512, **kw)
    load_s = time.time() - t0
    free_after = torch.cuda.mem_get_info()[0]
    rt.capture()
    gate = {k: (v if not isinstance(v, (int, float)) or isinstance(v, bool) else int(v))
            for k, v in getattr(rt, "draft_gate", {"reason": "original code (no gate)"}).items()}
    print(f"[{args.phase}] hog {args.hog} MiB, load {load_s:.1f}s, has_mtp {rt.has_mtp}, draft head "
          f"{rt.draft_head is not None}, embed_on_host {rt.embed_on_host}, kv_q8 {rt.kv_q8}, free after load "
          f"{free_after / 2**20:.0f} MiB; gate: {gate.get('reason')}", flush=True)
    settings = {
        "greedy": SamplingParams(temperature=0.0, top_k=1),
        "sample": SamplingParams(temperature=0.8, top_k=40, top_p=0.95, min_p=0.05, seed=1234),
    }
    results = []
    for i, prompt in enumerate(PROMPTS):
        ids = tok.encode(prompt, add_special_tokens=False).ids
        for name, params in settings.items():
            cool()
            plain, st0 = rt.generate(ids, params, max_new_tokens=args.n, stop_ids=STOP, speculative=False)
            cool()
            spec, st1 = rt.generate(ids, params, max_new_tokens=args.n, stop_ids=STOP, speculative=True)
            acc = getattr(rt, "last_accept_rate", None) if rt.has_mtp else None
            results.append({"prompt": i, "setting": name, "plain": plain, "spec": spec,
                            "plain_tps": st0.decode_tps, "spec_tps": st1.decode_tps, "accept": acc})
            print(f"  p{i} {name:6s} plain {len(plain):2d} tok {st0.decode_tps:6.2f} tok/s | spec {len(spec):2d} tok "
                  f"{st1.decode_tps:6.2f} tok/s accept {acc if acc is None else round(acc, 2)} | spec == plain: "
                  f"{spec == plain}", flush=True)
    cool()
    step = rt.bench_decode(16, pos=16)
    mstep = rt.bench_decode(16, pos=16, speculative=True) if rt.has_mtp else None
    print(f"  bench pos16: plain step {step * 1e3:.1f} ms" + (f", MTP step {mstep * 1e3:.1f} ms" if mstep else ""))
    json.dump({"phase": args.phase, "hog": args.hog, "gate": gate, "has_mtp": rt.has_mtp,
               "draft_head": rt.draft_head is not None, "embed_on_host": rt.embed_on_host, "kv_q8": rt.kv_q8,
               "load_s": load_s, "free_after_load": int(free_after), "plain_step_s": step, "mtp_step_s": mstep,
               "results": results}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    del rt, hog


if __name__ == "__main__":
    main()
