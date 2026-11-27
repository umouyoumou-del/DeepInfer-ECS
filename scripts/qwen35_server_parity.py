"""Compare the DeepInfer server with a running llama-server on identical chat requests.

    python scripts/qwen35_server_parity.py --meta META_DIR --ours http://127.0.0.1:8450 \
        --llama http://127.0.0.1:8448

1. prompt rendering: llama-server /apply-template vs. our template;
2. tokenization: llama-server /tokenize vs. tokenizers;
3. greedy chat completions from both servers (texts must match), timings side by side;
4. optional sampled requests with MaiBot's settings (speed only).
Keys come from LLAMA_API_KEY / OUR_API_KEY or the systemd units; never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request

CHATS = [
    [{"role": "system", "content": "你是群聊里的猫娘“小夜”，说话可爱，句尾常带“喵”。不要使用表情符号。"},
     {"role": "user", "content": "[群聊] 阿哲：今天下雨了不想上课\n[群聊] 小林：我也是😭\n请你回复阿哲。"}],
    [{"role": "system", "content": "You are Nyx, a witty roleplay partner. Stay in character."},
     {"role": "user", "content": "*pushes open the tavern door* Describe what I see."},
     {"role": "assistant", "content": "*Warm light spills out.* The tavern smells of smoke and spiced wine."},
     {"role": "user", "content": [{"type": "text", "text": "I walk to the bar and order a drink. What happens?"}]}],
    [{"role": "user", "content": "用 Python 写一个函数，判断一个字符串是不是回文，并解释思路。"}],
]


def key_from_unit(unit: str) -> str:
    try:
        text = subprocess.run(["systemctl", "cat", unit], capture_output=True, text=True).stdout
        m = re.search(r"--api-key\s+(\S+)", text)
        if m:
            return m.group(1)
        m = re.search(r"--api-key-file\s+(\S+)", text)
        if m:
            return open(m.group(1)).read().strip()
    except Exception:
        pass
    return ""


def post(url: str, path: str, body: dict, key: str, timeout: float = 900) -> tuple[int, dict]:
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--ours", default="http://127.0.0.1:8450")
    ap.add_argument("--llama", default="http://127.0.0.1:8448")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--sampled", type=int, default=2)
    ap.add_argument("--long", type=int, nargs="*", default=[], help="also run group-chat prompts of ~N tokens")
    args = ap.parse_args()
    from tokenizers import Tokenizer

    from deepinfer.qwen35.server import ChatTemplate

    lkey = os.environ.get("LLAMA_API_KEY") or key_from_unit("llamacpp-nyx")
    okey = os.environ.get("OUR_API_KEY") or lkey
    tok = Tokenizer.from_file(os.path.join(args.meta, "tokenizer.json"))
    tmpl = ChatTemplate(open("/root/di_work/chat_template.jinja", encoding="utf-8").read())
    for i, msgs in enumerate(CHATS):
        code, res = post(args.llama, "/apply-template", {"messages": msgs}, lkey)
        theirs = res.get("prompt", "")
        mine = tmpl.render(msgs)
        print(f"chat {i}: template identical: {theirs == mine} ({len(mine)} chars)")
        if theirs != mine:
            print("   llama:", repr(theirs[-160:]))
            print("   ours :", repr(mine[-160:]))
        code, res = post(args.llama, "/tokenize", {"content": mine, "add_special": False, "parse_special": True}, lkey)
        ltoks = res.get("tokens", [])
        otoks = tok.encode(mine, add_special_tokens=False).ids
        print(f"        tokens identical: {ltoks == otoks} ({len(otoks)} tokens)")
    for i, msgs in enumerate(CHATS):
        body = {"model": "nyx-rp-9b", "messages": msgs, "max_tokens": args.max_tokens, "temperature": 0,
                "top_k": 1, "cache_prompt": False}
        t0 = time.time()
        c1, r1 = post(args.llama, "/v1/chat/completions", body, lkey)
        t1 = time.time()
        c2, r2 = post(args.ours, "/v1/chat/completions", body, okey)
        t2 = time.time()
        a = r1.get("choices", [{}])[0].get("message", {}).get("content")
        b = r2.get("choices", [{}])[0].get("message", {}).get("content")
        lt, ot = r1.get("timings", {}), r2.get("timings", {})
        print(f"\ngreedy chat {i}: same text: {a == b}; llama {t1 - t0:.1f}s (prompt {lt.get('prompt_per_second', 0):.0f} "
              f"tok/s, gen {lt.get('predicted_per_second', 0):.1f} tok/s) | ours {t2 - t1:.1f}s (prompt "
              f"{ot.get('prompt_per_second', 0):.0f} tok/s, gen {ot.get('predicted_per_second', 0):.1f} tok/s, "
              f"mtp {ot.get('mtp_accept_rate')})  usage {r1.get('usage')} vs {r2.get('usage')}")
        if a != b:
            print("   llama:", repr((a or "")[:200]))
            print("   ours :", repr((b or "")[:200]))
    for target in args.long:
        lines, n = [], 0
        names = ["阿哲", "小林", "老王", "Mika", "糖糖", "阿杰"]
        topics = ["今天食堂的饭好难吃", "有人周末去爬山吗", "我新买的键盘到了，手感超好", "原神新版本的剧情好感人",
                  "期末考试好难啊", "谁知道附近有什么好吃的火锅店", "我家猫又把杯子打碎了", "晚上一起开黑吗"]
        i = 0
        while n < target:
            lines.append(f"[{names[i % 6]}]：{topics[i % 8]}，你们觉得呢？第{i}条消息。")
            n = len(lines) * 20
            i += 1
        msgs = [{"role": "system", "content": "你是群聊里的猫娘“小夜”，根据下面的聊天记录自然地回复一句。"},
                {"role": "user", "content": "\n".join(lines) + "\n请回复最后一条消息。"}]
        body = {"model": "nyx-rp-9b", "messages": msgs, "max_tokens": 128, "temperature": 0.4, "top_k": 40,
                "top_p": 0.95, "min_p": 0.05}
        t0 = time.time()
        c1, r1 = post(args.llama, "/v1/chat/completions", body, lkey)
        t1 = time.time()
        c2, r2 = post(args.ours, "/v1/chat/completions", body, okey)
        t2 = time.time()
        lt, ot = r1.get("timings", {}), r2.get("timings", {})
        print(f"\nlong chat ~{target}: llama {c1} {t1 - t0:.1f}s (prompt {lt.get('prompt_n')} tok at "
              f"{lt.get('prompt_per_second', 0):.0f} tok/s, gen {lt.get('predicted_n')} at "
              f"{lt.get('predicted_per_second', 0):.1f} tok/s){'' if c1 == 200 else ' ' + str(r1.get('error', {}).get('message'))[:90]}"
              f" | ours {c2} {t2 - t1:.1f}s (prompt {ot.get('prompt_n')} tok at {ot.get('prompt_per_second', 0):.0f} "
              f"tok/s, gen {ot.get('predicted_n')} at {ot.get('predicted_per_second', 0):.1f} tok/s, "
              f"mtp {ot.get('mtp_accept_rate')})", flush=True)
    for i in range(args.sampled):
        body = {"model": "nyx-rp-9b", "messages": CHATS[i % len(CHATS)], "max_tokens": 256, "temperature": 0.4,
                "top_k": 40, "top_p": 0.95, "min_p": 0.05}
        c2, r2 = post(args.ours, "/v1/chat/completions", body, okey)
        ot = r2.get("timings", {})
        print(f"sampled {i}: {c2} gen {ot.get('predicted_n')} tok at {ot.get('predicted_per_second', 0):.1f} tok/s, "
              f"mtp accept {ot.get('mtp_accept_rate')}: {r2['choices'][0]['message']['content'][:80]!r}")


if __name__ == "__main__":
    main()
