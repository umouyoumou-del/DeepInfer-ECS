"""Ling-3.0 server tests with a scripted runtime (needs the Ling tokenizer + chat template; skipped without)."""

from __future__ import annotations

import json
import os
import threading
import urllib.request

import pytest

from deepinfer.ling3 import server as S
from deepinfer.ling3.runtime import GenerationStats

META = os.environ.get("LING3_META", "/root/autodl-tmp/mimicat2/meta/ling3-flash")


# ---------------------------------------------------------------------------------------- pure helpers
def test_split_reasoning():
    assert S.split_reasoning("想一想</think>\n答案", True) == ("答案", "想一想")
    assert S.split_reasoning("还在想", True) == ("", "还在想")
    assert S.split_reasoning("直接回答", False) == ("直接回答", None)


def test_parse_tool_calls_types():
    tools = [{"type": "function", "function": {"name": "lookup_code", "parameters": {"type": "object", "properties": {
        "code": {"type": "string"}, "n": {"type": "integer"}, "opts": {"type": "object"}}}}}]
    text = ("先查一下\n<tool_call>lookup_code\n<arg_key>code</arg_key>\n<arg_value>007</arg_value>"
            "<arg_key>n</arg_key>\n<arg_value>3</arg_value><arg_key>opts</arg_key>\n<arg_value>{\"a\": 1}</arg_value>\n"
            "</tool_call>\n<tool_call>web_search\n<arg_key>query</arg_key>\n<arg_value>x y</arg_value>\n</tool_call>")
    content, calls = S.parse_tool_calls(text, tools)
    assert content == "先查一下"
    assert calls == [{"name": "lookup_code", "arguments": {"code": "007", "n": 3, "opts": {"a": 1}}},
                     {"name": "web_search", "arguments": {"query": "x y"}}]


def test_stream_router_boundaries():
    r = S.StreamRouter(thinking=True)
    out = []
    for piece in ["推理一", "</thi", "nk>\n回答", "开头<tool", "_call>web_search\n..."]:
        out += r.feed(piece)
    assert "".join(t for k, t in out if k == "reasoning") == "推理一"
    assert "".join(t for k, t in out if k == "content") == "回答开头"


# ---------------------------------------------------------------------------------------- HTTP
class ScriptedRuntime:
    def __init__(self, tok, scripts):
        self.tok, self.scripts, self.prompts = tok, list(scripts), []

    def generate(self, prompt_ids, params, *, max_new_tokens=256, stop_ids=(), on_token=None, speculative=True):
        self.prompts.append(self.tok.decode(prompt_ids, skip_special_tokens=False))
        ids = self.tok.encode(self.scripts.pop(0), add_special_tokens=False).ids
        out = []
        for t in ids:
            out.append(t)
            if on_token is not None and on_token(t) is False:
                break
        return out, GenerationStats(prompt_tokens=len(prompt_ids), completion_tokens=len(out), decode_s=0.01,
                                    finish_reason="stop")


@pytest.fixture()
def serve():
    if not os.path.isfile(os.path.join(META, "tokenizer.json")):
        pytest.skip("Ling tokenizer not available")
    servers = []

    def start(scripts, **over):
        args = S.build_parser().parse_args(["-m", META, "--port", "0", "--web-search", "http://unused"])
        for k, v in over.items():
            setattr(args, k, v)
        S.STATE = S.State(args)
        S.STATE.search = lambda q, lang=None: f"[1] 上海今日多云 14~19℃\nhttps://weather.example.com\n({q})"
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(META, "tokenizer.json"))
        rt = ScriptedRuntime(tok, scripts)
        S.STATE.load(runtime=rt)
        httpd = S._Server(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}", rt
    yield start
    for h in servers:
        h.shutdown()


def _post(url, body, stream=False):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read().decode()
    if not stream:
        return json.loads(raw)
    return [json.loads(x[6:]) for x in raw.split("\n\n") if x.startswith("data: {")]


ROUND1 = "需要实时信息，先搜索。</think><tool_call>web_search\n<arg_key>query</arg_key>\n<arg_value>上海 今天 天气</arg_value>\n</tool_call>"
ROUND2 = "结果[1]给出了温度。</think>上海今天多云，14~19℃（来源：[1]）。"


def test_builtin_search_non_stream(serve):
    url, rt = serve([ROUND1, ROUND2])
    r = _post(url, {"messages": [{"role": "user", "content": "今天上海天气怎么样？"}], "web_search": True,
                    "chat_template_kwargs": {"enable_thinking": True}})
    msg = r["choices"][0]["message"]
    assert r["choices"][0]["finish_reason"] == "stop"
    assert msg["content"] == "上海今天多云，14~19℃（来源：[1]）。"
    assert "先搜索" in msg["reasoning_content"] and "给出了温度" in msg["reasoning_content"]
    assert r["timings"]["searches"][0]["query"] == "上海 今天 天气"
    assert "# Tools" in rt.prompts[0] and "web_search" in rt.prompts[0]
    second = rt.prompts[1]
    assert "<role>OBSERVATION</role>" in second and "上海今日多云" in second
    assert second.rstrip().endswith("<role>ASSISTANT</role>\n<think>")


def test_builtin_search_stream(serve):
    url, _ = serve([ROUND1, ROUND2])
    chunks = _post(url, {"messages": [{"role": "user", "content": "今天上海天气怎么样？"}], "web_search": True,
                         "stream": True, "chat_template_kwargs": {"enable_thinking": True}}, stream=True)
    deltas = [c["choices"][0]["delta"] for c in chunks]
    content = "".join(d.get("content") or "" for d in deltas)
    reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
    assert content == "上海今天多云，14~19℃（来源：[1]）。"
    assert "[web_search] 上海 今天 天气" in reasoning and "<tool_call>" not in content + reasoning
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and chunks[-1]["usage"]["completion_tokens"] > 0


def test_client_tools_are_returned(serve):
    url, _ = serve(["<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n</tool_call>"])
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r = _post(url, {"messages": [{"role": "user", "content": "Weather in Tokyo?"}], "tools": tools})
    ch = r["choices"][0]
    assert ch["finish_reason"] == "tool_calls"
    fn = ch["message"]["tool_calls"][0]["function"]
    assert fn["name"] == "get_weather" and json.loads(fn["arguments"]) == {"city": "Tokyo"}


def test_roleplay_plain_chat(serve):
    url, rt = serve(["いらっしゃいませ！今日は何にしますか？"])
    r = _post(url, {"messages": [{"role": "system", "content": "あなたは猫耳の店員「白雪」。"},
                                 {"role": "user", "content": "こんにちは"}], "web_search": False})
    assert r["choices"][0]["message"]["content"] == "いらっしゃいませ！今日は何にしますか？"
    assert "reasoning_content" not in r["choices"][0]["message"]
    assert "# Tools" not in rt.prompts[0] and rt.prompts[0].endswith("<role>ASSISTANT</role>\n<think></think>")

