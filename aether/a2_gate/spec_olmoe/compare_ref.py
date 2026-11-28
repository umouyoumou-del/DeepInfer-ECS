"""Converted GGUF (llama.cpp) vs the fp32 reference written from OLMo's code: greedy agreement, gaps at divergences."""
import json

ref = json.load(open("runs/ref_530m.json"))
for name in ("530m_f16", "530m_q4_0"):
    got = json.load(open(f"runs/greedy_{name}.json"))["tokens"]
    for i, (r, t) in enumerate(zip(ref, got)):
        rt, gaps = r["tokens"], [g for _, g in r["top1_logprob_and_gap"]]
        d = next((j for j, (a, b) in enumerate(zip(rt, t)) if a != b), None)
        if d is None:
            print(f"{name} prompt {i}: identical over {len(rt)} tokens (smallest reference top1-top2 gap "
                  f"{min(gaps):.4f} nats)")
        else:
            print(f"{name} prompt {i}: first difference at token {d}: reference {rt[d]} vs llama.cpp {t[d]}; "
                  f"reference top1-top2 gap there {gaps[d]:.4f} nats (median gap {sorted(gaps)[len(gaps) // 2]:.3f})")
