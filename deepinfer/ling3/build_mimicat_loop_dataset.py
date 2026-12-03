"""Dataset builder & HuggingFace streaming curator for MimiCat V1 (120B) Sandwich Loop training.

Curates a balanced, length-bounded JSONL corpus with per-sample ``target_loops`` (1..3) and
``enable_thinking`` flags tailored to weight-tied Sandwich Loop MoE fine-tuning (preserving
the 120B parameter count while teaching ``loop_alpha``, ``step_embed``, and ``halt_gate``):

  1. High-density multi-hop reasoning (``target_loops = 2..3``, ``enable_thinking = True``):
     - ``GAIR/LIMO`` (817 curated high-leverage math/reasoning traces)
     - ``simplescaling/s1K-1.1`` (1,000 cross-domain R1 reasoning traces)
     - ``Congliu/Chinese-DeepSeek-R1-Distill-data-110k`` (Chinese math, STEM & logic traps)
     - ``nvidia/OpenCodeReasoning`` (difficulty-stratified Python reasoning -> loops 1/2/3)
  2. Implicit / compressed-``<think>`` Loop booster (default 20% of ``target_loops >= 2``):
     - Compresses verbose ``<think>`` traces into a concise 1-line plan so gradients flow into
       recurrent latent passes rather than verbose token generation.
  3. Trilingual ``target_loops = 1`` fast-exit & natural prose anchors (``enable_thinking = False``):
     - ``m-a-p/COIG-CQIA`` (human-written Chinese Q&A/writing, zero AI boilerplate)
     - ``NousResearch/Hermes-3-Dataset`` (English roleplay & creative writing)
     - ``Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K`` (natural non-thinking Japanese)
  4. Native Ling ``<tool_call>`` function-calling traces (``target_loops = 2``):
     - ``Salesforce/xlam-function-calling-60k`` converted to ``<tool_call>...<arg_key>...`` markup.

Usage:
  # Stream & curate 5,000 balanced samples directly from Hugging Face Hub:
  python -m deepinfer.ling3.build_mimicat_loop_dataset --mode hf --out data/mimicat_loop_5k.jsonl --total 5000

  # Generate offline trilingual + tool + Loop seed dataset (for smoke tests / air-gapped dev):
  python -m deepinfer.ling3.build_mimicat_loop_dataset --mode seed --out data/mimicat_loop_seed.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .server import DEFAULT_SYSTEM, WEB_SEARCH_TOOL

THINK_TAG_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.S)


def format_ling_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Format a tool invocation using MimiCat V1 / Ling-3.0 native markup (see server.py)."""
    parts = [f"<tool_call>\n{name}"]
    for k, v in arguments.items():
        val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        parts.append(f"\n<arg_key>{k}</arg_key><arg_value>{val_str}</arg_value>")
    parts.append("</tool_call>")
    return "".join(parts)


def compress_reasoning_for_loop(reasoning: str) -> str:
    """Keep only a concise 1-sentence plan so multi-hop computation is forced into latent Loop passes."""
    lines = [ln.strip() for ln in reasoning.strip().splitlines() if ln.strip()]
    if not lines:
        return "先在隐状态中逐步推演关键约束，再直接给出结论。"
    first = lines[0]
    if len(first) > 96:
        first = first[:96].rstrip(" ,.;，。；") + "…"
    return first


def build_assistant_content(
    answer: str,
    reasoning: str | None = None,
    *,
    enable_thinking: bool = True,
    implicit_compress: bool = False,
) -> str:
    ans = answer.strip()
    if not enable_thinking:
        return ans
    r_txt = (reasoning or "").strip()
    if implicit_compress:
        r_txt = compress_reasoning_for_loop(r_txt)
    return f"<think>\n{r_txt}\n</think>\n{ans}" if r_txt else f"<think>\n</think>\n{ans}"


def make_record(
    messages: list[dict[str, str]],
    *,
    target_loops: int,
    enable_thinking: bool,
    bucket: str,
    lang: str,
    source: str,
    tools: list[dict[str, Any]] | None = None,
    implicit_loop: bool = False,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "messages": messages,
        "enable_thinking": bool(enable_thinking),
        "target_loops": max(1, int(target_loops)),
        "bucket": bucket,
        "lang": lang,
        "source": source,
        "implicit_loop": bool(implicit_loop),
    }
    if tools:
        rec["tools"] = tools
    return rec


def _split_think_if_embedded(text: str) -> tuple[str | None, str]:
    m = THINK_TAG_RE.match(text or "")
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, (text or "").strip()


def _maybe_prepend_persona(
    messages: list[dict[str, str]], lang: str, rng: random.Random, prob: float
) -> list[dict[str, str]]:
    if not messages or messages[0].get("role") == "system":
        return messages
    if lang in DEFAULT_SYSTEM and rng.random() < prob:
        return [{"role": "system", "content": DEFAULT_SYSTEM[lang]}, *messages]
    return messages


def _within_char_budget(messages: list[dict[str, str]], max_chars: int) -> bool:
    total = sum(len(m.get("content", "")) for m in messages)
    return 12 <= total <= max_chars


# ---------------------------------------------------------------------------
# Offline Curated Seed Corpus (zh / en / ja + <think> + implicit + <tool_call>)
# ---------------------------------------------------------------------------

def build_seed_records(
    *,
    implicit_ratio: float = 0.25,
    persona_prob: float = 0.5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    raw_reasoning = [
        # (lang, target_loops, user_prompt, reasoning, final_answer, source_tag)
        (
            "zh", 3,
            "甲、乙、丙三人中只有一人说了真话。甲说：“乙在说谎。”乙说：“丙在说谎。”丙说：“甲和乙都在说谎。”请问谁说了真话？",
            "1. 假设甲说真话，则乙说谎，进而丙说真话，出现两人说真话，矛盾。\n"
            "2. 假设乙说真话，则丙说谎（即并非甲乙都说谎，符合乙真甲假），且甲说“乙说谎”为假，完全自洽。\n"
            "3. 假设丙说真话，则甲乙都说谎，但甲说谎意味着乙说真话，矛盾。",
            "乙说了真话，甲和丙都在说谎。",
            "seed:logic_zh",
        ),
        (
            "en", 3,
            "Find all positive integers n such that n^2 + 19n + 48 is a perfect square.",
            "1. Complete the square: 4(n^2 + 19n + 48) = (2n + 19)^2 - 361 + 192 = (2n + 19)^2 - 169.\n"
            "2. Let n^2 + 19n + 48 = k^2 (k > 0). Then (2n + 19)^2 - (2k)^2 = 169.\n"
            "3. Factor: (2n + 19 - 2k)(2n + 19 + 2k) = 169. Since n, k >= 1, 2n + 19 + 2k > 21, so the factor pair of 169 must be (1, 169).\n"
            "4. Adding the two factors gives 4n + 38 = 170 -> 4n = 132 -> n = 33 (with k = 42).",
            "The unique positive integer solution is `n = 33` (giving `33^2 + 19*33 + 48 = 1764 = 42^2`).",
            "seed:math_en",
        ),
        (
            "en", 2,
            "What is the exact output of this Python snippet?\n```python\nx = [1, 2, 3, 4]\nfor i in range(len(x) - 1):\n    x[i + 1] += x[i] * (-1) ** i\nprint(x)\n```",
            "1. i=0: (-1)**0 = 1, x[1] = 2 + 1*1 = 3 -> [1, 3, 3, 4].\n"
            "2. i=1: (-1)**1 = -1, x[2] = 3 + 3*(-1) = 0 -> [1, 3, 0, 4].\n"
            "3. i=2: (-1)**2 = 1, x[3] = 4 + 0*1 = 4 -> [1, 3, 0, 4].",
            "`[1, 3, 0, 4]`",
            "seed:code_en",
        ),
        (
            "ja", 2,
            "ある箱に赤玉4個と白玉6個が入っています。同時に2個取り出すとき、少なくとも1個が赤玉である確率を既約分数で求めてください。",
            "1. 全体で10個から2個選ぶ組合せは C(10, 2) = 45 通り。\n"
            "2. 余事象（2個とも白玉）は C(6, 2) = 15 通り。\n"
            "3. よって求める確率は 1 - 15/45 = 30/45 = 2/3。",
            "求める確率は **2/3** です（余事象である「2個とも白玉」の確率 15/45 = 1/3 を 1 から引いて求められます）。",
            "seed:math_ja",
        ),
        (
            "zh", 2,
            "弱智吧提问：为什么我把手机调成飞行模式放在桌子上，它还是没有飞起来？",
            "识别语义双关陷阱：“飞行模式”是关闭蜂窝移动通信、Wi-Fi与蓝牙射频模块的软件状态，并非赋予设备空气动力学升力。",
            "因为“飞行模式”只是关掉了手机的无线信号发射模块，方便你在坐飞机时不干扰航电设备，并没有给手机装螺旋桨——想让它上天还是得买张机票带它上去。",
            "seed:trap_zh",
        ),
    ]

    raw_fast_exit = [
        # (lang, sys_prompt_or_none, user_prompt, direct_reply, bucket)
        (
            "zh",
            "场景：雨夜旧书店。你是守店人沈砚，说话克制、带一点冷幽默。",
            "（推门进来抖了抖伞上的水）这么晚还没打烊，是在等谁吗？",
            "沈砚头也没抬，把压在账本上的黄铜镇纸往旁边挪了半寸：“等雨停，顺便等哪个不看天气预报的人把门口的地毯踩湿。毛巾在左手边架子上，自己拿。”",
            "rp_fast_exit",
        ),
        (
            "en",
            DEFAULT_SYSTEM["en"],
            "Who are you, and what languages can we chat in?",
            "I'm MimiCat! We can chat, write stories, or roleplay in Chinese, English, or Japanese—whichever feels most natural to you.",
            "identity_fast_exit",
        ),
        (
            "ja",
            DEFAULT_SYSTEM["ja"],
            "雨の日の夜にぴったりの、短い書き出しを一文だけ書いて。",
            "窓を叩く雨粒のリズムが少しずつ遠のいた頃、冷めかけた珈琲の香りだけが部屋の輪郭を繋ぎ止めていた。",
            "rp_fast_exit",
        ),
        (
            "zh",
            DEFAULT_SYSTEM["zh"],
            "帮我把这句话改得更自然一点：“由于降雨的突然发生，导致我们原本计划好的郊游不得不宣告取消。”",
            "“突然下起雨来，原本约好的郊游只好取消了。”",
            "writing_fast_exit",
        ),
    ]

    records: list[dict[str, Any]] = []
    for idx, (lang, tloops, uprompt, rtrace, ans, src) in enumerate(raw_reasoning):
        imp = (idx % max(1, int(round(1.0 / max(implicit_ratio, 0.01)))) == 1) if implicit_ratio > 0 else False
        msgs = _maybe_prepend_persona(
            [
                {"role": "user", "content": uprompt},
                {
                    "role": "assistant",
                    "content": build_assistant_content(
                        ans, rtrace, enable_thinking=True, implicit_compress=imp
                    ),
                },
            ],
            lang,
            rng,
            persona_prob * 0.5,
        )
        records.append(
            make_record(
                msgs,
                target_loops=tloops,
                enable_thinking=True,
                bucket="reasoning_loop",
                lang=lang,
                source=src,
                implicit_loop=imp,
            )
        )

    for lang, sys_p, uprompt, reply, bkt in raw_fast_exit:
        msgs = []
        if sys_p:
            msgs.append({"role": "system", "content": sys_p})
        msgs.append({"role": "user", "content": uprompt})
        msgs.append({"role": "assistant", "content": reply})
        records.append(
            make_record(
                msgs,
                target_loops=1,
                enable_thinking=False,
                bucket=bkt,
                lang=lang,
                source=f"seed:{bkt}",
            )
        )

    # Tool-calling sample aligned with server.py WEB_SEARCH_TOOL & TOOL_RE
    tool_call_str = format_ling_tool_call("web_search", {"query": "Rust 2024 edition stabilization release notes"})
    tool_msgs = [
        {"role": "system", "content": DEFAULT_SYSTEM["zh"]},
        {"role": "user", "content": "帮我查一下 Rust 2024 edition 正式稳定的版本号和主要变化。"},
        {
            "role": "assistant",
            "content": build_assistant_content(
                tool_call_str,
                "用户询问具体版本发布信息，先调用 web_search 检索官方发布说明。",
                enable_thinking=True,
            ),
        },
    ]
    records.append(
        make_record(
            tool_msgs,
            target_loops=2,
            enable_thinking=True,
            bucket="tool_call",
            lang="zh",
            source="seed:web_search",
            tools=[WEB_SEARCH_TOOL],
        )
    )
    return records


# ---------------------------------------------------------------------------
# Hugging Face Streaming Converters (6 Curated Open-Source Buckets)
# ---------------------------------------------------------------------------

def _iter_hf_limo_and_s1k(limit: int, max_chars: int, implicit_ratio: float, rng: random.Random) -> list[dict[str, Any]]:
    from datasets import load_dataset
    out: list[dict[str, Any]] = []
    half = max(1, limit // 2)

    # 1. GAIR/LIMO
    ds_limo = load_dataset("GAIR/LIMO", split="train", streaming=True)
    for row in ds_limo:
        if len(out) >= half:
            break
        q = str(row.get("question") or "").strip()
        sol = str(row.get("solution") or "").strip()
        if not q or not sol:
            continue
        r_txt, ans = _split_think_if_embedded(sol)
        if r_txt is None:
            # Split last paragraph / boxed answer from step-by-step body
            paras = [p.strip() for p in sol.split("\n\n") if p.strip()]
            if len(paras) >= 2:
                r_txt, ans = "\n\n".join(paras[:-1]), paras[-1]
            else:
                r_txt, ans = sol, sol.splitlines()[-1]
        imp = rng.random() < implicit_ratio
        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": build_assistant_content(ans, r_txt, enable_thinking=True, implicit_compress=imp)},
        ]
        if _within_char_budget(msgs, max_chars):
            out.append(make_record(msgs, target_loops=3, enable_thinking=True, bucket="math_limo", lang="en", source="GAIR/LIMO", implicit_loop=imp))

    # 2. simplescaling/s1K-1.1
    ds_s1 = load_dataset("simplescaling/s1K-1.1", split="train", streaming=True)
    for row in ds_s1:
        if len(out) >= limit:
            break
        q = str(row.get("question") or "").strip()
        r_txt = str(row.get("deepseek_thinking_trajectory") or row.get("gemini_thinking_trajectory") or "").strip()
        ans = str(row.get("deepseek_attempt") or row.get("solution") or "").strip()
        if not (q and ans):
            continue
        imp = rng.random() < implicit_ratio
        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": build_assistant_content(ans, r_txt, enable_thinking=True, implicit_compress=imp)},
        ]
        if _within_char_budget(msgs, max_chars):
            out.append(make_record(msgs, target_loops=3, enable_thinking=True, bucket="reasoning_s1k", lang="en", source="simplescaling/s1K-1.1", implicit_loop=imp))
    return out


def _iter_hf_chinese_r1(limit: int, max_chars: int, implicit_ratio: float, rng: random.Random) -> list[dict[str, Any]]:
    from datasets import load_dataset
    out: list[dict[str, Any]] = []
    ds = load_dataset("Congliu/Chinese-DeepSeek-R1-Distill-data-110k", split="train", streaming=True)
    for row in ds:
        if len(out) >= limit:
            break
        inp = str(row.get("input") or "").strip()
        r_txt = str(row.get("reasoning_content") or "").strip()
        ans = str(row.get("content") or "").strip()
        repo = str(row.get("repo_name") or "")
        if not (inp and ans):
            continue
        tloops = 3 if any(k in repo.lower() for k in ("math", "stem", "ruozhiba")) else 2
        imp = rng.random() < implicit_ratio
        msgs = [
            {"role": "user", "content": inp},
            {"role": "assistant", "content": build_assistant_content(ans, r_txt, enable_thinking=True, implicit_compress=imp)},
        ]
        if _within_char_budget(msgs, max_chars):
            out.append(make_record(msgs, target_loops=tloops, enable_thinking=True, bucket="zh_r1_distill", lang="zh", source="Congliu/Chinese-DeepSeek-R1-Distill-data-110k", implicit_loop=imp))
    return out


def _iter_hf_opencode(limit: int, max_chars: int, implicit_ratio: float, rng: random.Random) -> list[dict[str, Any]]:
    from datasets import load_dataset
    out: list[dict[str, Any]] = []
    ds = load_dataset("nvidia/OpenCodeReasoning", "split_0", split="split_0", streaming=True)
    for row in ds:
        if len(out) >= limit:
            break
        q = str(row.get("input") or row.get("question") or "").strip()
        raw_out = str(row.get("output") or row.get("solution") or "").strip()
        diff = str(row.get("difficulty") or "medium").lower()
        if not (q and raw_out):
            continue
        r_txt, ans = _split_think_if_embedded(raw_out)
        if "easy" in diff:
            tloops = 1
        elif "hard" in diff or "div1" in diff:
            tloops = 3
        else:
            tloops = 2
        imp = (tloops >= 2) and (rng.random() < implicit_ratio)
        en_think = r_txt is not None or tloops >= 2
        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": build_assistant_content(ans, r_txt, enable_thinking=en_think, implicit_compress=imp)},
        ]
        if _within_char_budget(msgs, max_chars):
            out.append(make_record(msgs, target_loops=tloops, enable_thinking=en_think, bucket="code_reasoning", lang="en", source="nvidia/OpenCodeReasoning", implicit_loop=imp))
    return out


def _iter_hf_trilingual_fast_exit(limit: int, max_chars: int, persona_prob: float, rng: random.Random) -> list[dict[str, Any]]:
    from datasets import load_dataset
    out: list[dict[str, Any]] = []
    q_zh = max(1, int(limit * 0.45))
    q_en = max(1, int(limit * 0.35))
    q_ja = max(1, limit - q_zh - q_en)

    # Chinese human-written instruction/writing (COIG-CQIA)
    ds_zh = load_dataset("m-a-p/COIG-CQIA", "ruozhiba", split="train", streaming=True)
    c_zh = 0
    for row in ds_zh:
        if c_zh >= q_zh:
            break
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        ans = str(row.get("output") or "").strip()
        u = f"{inst}\n{inp}".strip() if inp else inst
        if not (u and ans):
            continue
        msgs = _maybe_prepend_persona(
            [{"role": "user", "content": u}, {"role": "assistant", "content": ans}],
            "zh", rng, persona_prob,
        )
        if _within_char_budget(msgs, max_chars):
            out.append(make_record(msgs, target_loops=1, enable_thinking=False, bucket="zh_human_fast_exit", lang="zh", source="m-a-p/COIG-CQIA"))
            c_zh += 1

    # English RP / dialogue (Hermes-3)
    ds_en = load_dataset("NousResearch/Hermes-3-Dataset", split="train", streaming=True)
    c_en = 0
    for row in ds_en:
        if c_en >= q_en:
            break
        convs = row.get("conversations") or []
        role_map = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}
        msgs = [
            {"role": role_map[m["from"]], "content": str(m.get("value") or "").strip()}
            for m in convs
            if isinstance(m, dict) and m.get("from") in role_map and str(m.get("value") or "").strip()
        ]
        if len(msgs) >= 2 and msgs[-1]["role"] == "assistant" and "<think>" not in msgs[-1]["content"]:
            msgs = _maybe_prepend_persona(msgs, "en", rng, persona_prob)
            if _within_char_budget(msgs, max_chars):
                out.append(make_record(msgs, target_loops=1, enable_thinking=False, bucket="en_rp_fast_exit", lang="en", source="NousResearch/Hermes-3-Dataset"))
                c_en += 1

    # Japanese natural non-thinking SFT
    ds_ja = load_dataset("Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K", split="train", streaming=True)
    c_ja = 0
    for row in ds_ja:
        if c_ja >= q_ja:
            break
        raw_msgs = row.get("messages") or row.get("conversations") or []
        msgs = [
            {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "").strip()}
            for m in raw_msgs
            if isinstance(m, dict) and str(m.get("content") or "").strip()
        ]
        if len(msgs) >= 2 and msgs[-1]["role"] == "assistant":
            msgs = _maybe_prepend_persona(msgs, "ja", rng, persona_prob)
            if _within_char_budget(msgs, max_chars):
                out.append(make_record(msgs, target_loops=1, enable_thinking=False, bucket="ja_natural_fast_exit", lang="ja", source="Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K"))
                c_ja += 1
    return out


def _iter_hf_xlam_tools(limit: int, max_chars: int) -> list[dict[str, Any]]:
    from datasets import load_dataset
    out: list[dict[str, Any]] = []
    ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train", streaming=True)
    for row in ds:
        if len(out) >= limit:
            break
        query = str(row.get("query") or "").strip()
        try:
            tools_raw = json.loads(row.get("tools") or "[]")
            answers_raw = json.loads(row.get("answers") or "[]")
        except (TypeError, ValueError):
            continue
        if not (query and tools_raw and answers_raw):
            continue
        oai_tools = [
            {"type": "function", "function": t} if "function" not in t else t
            for t in tools_raw if isinstance(t, dict)
        ]
        calls_txt = "\n".join(
            format_ling_tool_call(str(a.get("name")), dict(a.get("arguments") or {}))
            for a in answers_raw if isinstance(a, dict) and a.get("name")
        )
        if not calls_txt:
            continue
        msgs = [
            {"role": "user", "content": query},
            {
                "role": "assistant",
                "content": build_assistant_content(
                    calls_txt,
                    "Match user parameters against available tool schemas before emitting tool_call.",
                    enable_thinking=True,
                ),
            },
        ]
        if _within_char_budget(msgs, max_chars):
            out.append(make_record(msgs, target_loops=2, enable_thinking=True, bucket="tool_call", lang="en", source="Salesforce/xlam-function-calling-60k", tools=oai_tools))
    return out


def convert_local_jsonl(
    paths: Iterable[str | Path],
    *,
    max_chars: int = 6000,
    implicit_ratio: float = 0.20,
    persona_prob: float = 0.35,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Normalize local ShareGPT / OpenAI messages / R1-distill / prompt-response JSONL files."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "messages" in row and isinstance(row["messages"], list):
                    msgs = row["messages"]
                    en_think = bool(row.get("enable_thinking", "<think>" in msgs[-1].get("content", "")))
                    tloops = int(row.get("target_loops", 2 if en_think else 1))
                    if en_think and tloops >= 2 and rng.random() < implicit_ratio:
                        r_t, a_t = _split_think_if_embedded(msgs[-1]["content"])
                        if r_t:
                            msgs = [*msgs[:-1], {"role": "assistant", "content": build_assistant_content(a_t, r_t, enable_thinking=True, implicit_compress=True)}]
                            imp = True
                        else:
                            imp = False
                    else:
                        imp = False
                    if _within_char_budget(msgs, max_chars):
                        out.append(make_record(msgs, target_loops=tloops, enable_thinking=en_think, bucket=str(row.get("bucket", "local")), lang=str(row.get("lang", "zh")), source=str(p), tools=row.get("tools"), implicit_loop=imp))
                elif "input" in row and ("reasoning_content" in row or "content" in row):
                    r_t = str(row.get("reasoning_content") or "").strip()
                    ans = str(row.get("content") or row.get("output") or "").strip()
                    en_think = bool(r_t)
                    tloops = int(row.get("target_loops", 3 if en_think else 1))
                    imp = en_think and (rng.random() < implicit_ratio)
                    msgs = _maybe_prepend_persona(
                        [{"role": "user", "content": str(row["input"]).strip()},
                         {"role": "assistant", "content": build_assistant_content(ans, r_t, enable_thinking=en_think, implicit_compress=imp)}],
                        str(row.get("lang", "zh")), rng, persona_prob,
                    )
                    if _within_char_budget(msgs, max_chars):
                        out.append(make_record(msgs, target_loops=tloops, enable_thinking=en_think, bucket="local_r1", lang=str(row.get("lang", "zh")), source=str(p), implicit_loop=imp))
                elif "prompt" in row and "response" in row:
                    r_t, ans = _split_think_if_embedded(str(row["response"]))
                    en_think = bool(row.get("enable_thinking", r_t is not None))
                    tloops = int(row.get("target_loops", 2 if en_think else 1))
                    msgs = [
                        {"role": "user", "content": str(row["prompt"]).strip()},
                        {"role": "assistant", "content": build_assistant_content(ans, r_t, enable_thinking=en_think)},
                    ]
                    if _within_char_budget(msgs, max_chars):
                        out.append(make_record(msgs, target_loops=tloops, enable_thinking=en_think, bucket="local_pair", lang=str(row.get("lang", "en")), source=str(p)))
    return out


def write_dataset_and_manifest(records: list[dict[str, Any]], out_path: str | Path, seed: int = 42) -> dict[str, Any]:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)

    with open(out_p, "w", encoding="utf-8") as fh:
        for r in shuffled:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    buckets = Counter(r["bucket"] for r in shuffled)
    loops = Counter(str(r["target_loops"]) for r in shuffled)
    langs = Counter(r["lang"] for r in shuffled)
    manifest = {
        "model_target": "MimiCat V1 (120B weight-tied Sandwich Loop)",
        "total_records": len(shuffled),
        "implicit_loop_records": sum(1 for r in shuffled if r.get("implicit_loop")),
        "thinking_enabled_records": sum(1 for r in shuffled if r.get("enable_thinking")),
        "target_loops_distribution": dict(sorted(loops.items())),
        "bucket_distribution": dict(sorted(buckets.items())),
        "language_distribution": dict(sorted(langs.items())),
        "output_jsonl": str(out_p),
    }
    manifest_p = out_p.with_suffix(".manifest.json")
    with open(manifest_p, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build MimiCat V1 (120B) Sandwich Loop Training Dataset")
    ap.add_argument("--mode", choices=("hf", "local", "seed"), default="hf")
    ap.add_argument("--out", required=True, help="Output JSONL file path")
    ap.add_argument("--inputs", nargs="*", default=[], help="Input JSONL files when --mode local")
    ap.add_argument("--total", type=int, default=5000, help="Target sample count when --mode hf")
    ap.add_argument("--max-chars", type=int, default=6000, help="Max total characters per sample (~1.5k-2k tokens)")
    ap.add_argument("--implicit-ratio", type=float, default=0.20, help="Fraction of multi-loop samples with compressed <think>")
    ap.add_argument("--persona-prob", type=float, default=0.35, help="Probability of prepending MimiCat trilingual persona")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    if args.mode == "seed":
        records = build_seed_records(implicit_ratio=args.implicit_ratio, persona_prob=args.persona_prob, seed=args.seed)
    elif args.mode == "local":
        if not args.inputs:
            ap.error("--mode local requires at least one path in --inputs")
        records = convert_local_jsonl(
            args.inputs,
            max_chars=args.max_chars,
            implicit_ratio=args.implicit_ratio,
            persona_prob=args.persona_prob,
            seed=args.seed,
        )
    else:
        n_limo = max(1, int(args.total * 0.24))
        n_zh_r1 = max(1, int(args.total * 0.24))
        n_code = max(1, int(args.total * 0.16))
        n_fast = max(1, int(args.total * 0.28))
        n_tool = max(1, args.total - n_limo - n_zh_r1 - n_code - n_fast)
        records = []
        records.extend(_iter_hf_limo_and_s1k(n_limo, args.max_chars, args.implicit_ratio, rng))
        records.extend(_iter_hf_chinese_r1(n_zh_r1, args.max_chars, args.implicit_ratio, rng))
        records.extend(_iter_hf_opencode(n_code, args.max_chars, args.implicit_ratio, rng))
        records.extend(_iter_hf_trilingual_fast_exit(n_fast, args.max_chars, args.persona_prob, rng))
        records.extend(_iter_hf_xlam_tools(n_tool, args.max_chars))

    manifest = write_dataset_and_manifest(records, args.out, seed=args.seed)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
