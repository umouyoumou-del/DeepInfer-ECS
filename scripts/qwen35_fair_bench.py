"""Fair llama-server vs. DeepInfer comparison on MaiBot-like long chats (thermal-controlled).

    python scripts/qwen35_fair_bench.py --tokens 4600 --runs 2

Before every request the GPU must be back at <= --cool C; the order alternates
(llama, ours, ours, llama, ...) so neither server always gets the cooler card.
Reports prompt / generation throughput and end-to-end latency of each request.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import time

from qwen35_server_parity import key_from_unit, post


def gpu() -> tuple[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(",")
    return int(out[0]), int(out[1])


def cool(limit: int) -> None:
    while gpu()[0] > limit:
        time.sleep(3)


def chat(target: int, seed: int) -> list[dict]:
    names = ["阿哲", "小林", "老王", "Mika", "糖糖", "阿杰", "木木", "Leo"]
    topics = ["今天食堂的饭好难吃", "有人周末去爬山吗", "我新买的键盘到了，手感超好", "原神新版本的剧情好感人",
              "期末考试好难啊", "谁知道附近有什么好吃的火锅店", "我家猫又把杯子打碎了", "晚上一起开黑吗",
              "刚看完一部电影，结局好意外", "明天降温记得多穿点"]
    lines, i = [], 0
    while len(lines) * 21 < target:
        lines.append(f"[{names[(i * 3 + seed) % 8]}]：{topics[(i * 7 + seed) % 10]}（第{i}条）")
        i += 1
    return [{"role": "system", "content": "你是群聊里的猫娘“小夜”，性格活泼。根据聊天记录，自然地回复最后一条消息，"
                                          "不要复述记录。"},
            {"role": "user", "content": "\n".join(lines) + "\n现在轮到你说话了。"}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="http://127.0.0.1:8450")
    ap.add_argument("--llama", default="http://127.0.0.1:8448")
    ap.add_argument("--tokens", type=int, default=4600)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--cool", type=int, default=74)
    args = ap.parse_args()
    lkey = os.environ.get("LLAMA_API_KEY") or key_from_unit("llamacpp-nyx")
    okey = os.environ.get("OUR_API_KEY") or lkey
    results = {"llama": [], "ours": []}
    order = []
    for r in range(args.runs):
        order += (["llama", "ours"] if r % 2 == 0 else ["ours", "llama"])
    for k, who in enumerate(order):
        msgs = chat(args.tokens, seed=k // 2)
        body = {"model": "nyx-rp-9b", "messages": msgs, "max_tokens": args.max_tokens, "temperature": 0.4,
                "top_k": 40, "top_p": 0.95, "min_p": 0.05, "seed": 1234 + k}
        cool(args.cool)
        t_start, c_start = gpu()
        t0 = time.time()
        code, res = post(args.llama if who == "llama" else args.ours, "/v1/chat/completions", body,
                         lkey if who == "llama" else okey)
        dt = time.time() - t0
        t_end, c_end = gpu()
        tm = res.get("timings", {})
        row = {"total_s": dt, "prompt_n": tm.get("prompt_n"), "prompt_tps": tm.get("prompt_per_second", 0),
               "gen_n": tm.get("predicted_n"), "gen_tps": tm.get("predicted_per_second", 0),
               "mtp": tm.get("mtp_accept_rate")}
        results[who].append(row)
        print(f"{who:<5} run {k}: HTTP {code} total {dt:5.1f}s | prompt {row['prompt_n']} tok at {row['prompt_tps']:.0f} "
              f"tok/s | gen {row['gen_n']} tok at {row['gen_tps']:.1f} tok/s | mtp {row['mtp']} | "
              f"GPU {t_start}C/{c_start}MHz -> {t_end}C/{c_end}MHz", flush=True)
    for who, rows in results.items():
        if rows:
            print(f"{who:<5} mean: prompt {statistics.mean(r['prompt_tps'] for r in rows):.0f} tok/s, gen "
                  f"{statistics.mean(r['gen_tps'] for r in rows):.1f} tok/s, total "
                  f"{statistics.mean(r['total_s'] for r in rows):.1f}s")


if __name__ == "__main__":
    main()
