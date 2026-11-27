"""Request handling of the fast Qwen3.5 OpenAI server (no GPU needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("jinja2")

from deepinfer.qwen35 import server as S  # noqa: E402

TEMPLATE = (Path(__file__).parent / "data" / "qwen35_chat_template.jinja").read_text(encoding="utf-8")


def test_template_renders_like_llama_server_without_thinking():
    t = S.ChatTemplate(TEMPLATE, enable_thinking=False)
    text = t.render([{"role": "system", "content": "  你是猫娘。 "},
                     {"role": "user", "content": [{"type": "text", "text": "你好"}]}])
    assert text == ("<|im_start|>system\n你是猫娘。<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_template_history_and_thinking_flag():
    t = S.ChatTemplate(TEMPLATE)
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "<think>x</think>\nb"},
            {"role": "user", "content": "c"}]
    text = t.render(msgs, enable_thinking=True)
    assert "<|im_start|>assistant\nb<|im_end|>" in text            # old reasoning dropped
    assert text.endswith("<|im_start|>assistant\n<think>\n")


def test_template_tools_block():
    t = S.ChatTemplate(TEMPLATE)
    tools = [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]
    text = t.render([{"role": "user", "content": "几点了"}], tools=tools)
    assert text.startswith("<|im_start|>system\n# Tools")
    assert '"name": "get_time"' in text


def test_template_errors_become_400():
    t = S.ChatTemplate(TEMPLATE)
    with pytest.raises(S.RequestError) as e:
        t.render([{"role": "assistant", "content": "x"}])
    assert e.value.status == 400


def test_images_rejected_like_llama_server():
    with pytest.raises(S.RequestError) as e:
        S.check_messages([{"role": "user", "content": [{"type": "text", "text": "看图"},
                                                        {"type": "image_url", "image_url": {"url": "data:..."}}]}])
    assert e.value.status == 500 and "image input is not supported" in e.value.message


def test_reasoning_and_tool_call_parsing():
    content, reasoning = S.split_reasoning("<think>\nhmm\n</think>\n\n你好")
    assert content == "你好" and reasoning == "hmm"
    text = ("我查一下。\n\n<tool_call>\n<function=get_time>\n<parameter=tz>\nAsia/Shanghai\n</parameter>\n"
            "<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>")
    content, calls = S.parse_tool_calls(text)
    assert content == "我查一下。"
    assert calls[0]["function"]["name"] == "get_time"
    assert json.loads(calls[0]["function"]["arguments"]) == {"tz": "Asia/Shanghai", "n": 3}


class _FakeTok:
    """Each id is one character; 0x101 starts an unfinished multi-byte sequence."""

    def __init__(self, text):
        self.chars = list(text)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.chars[i] for i in ids)


def test_text_stream_stop_strings_hold_back_prefixes():
    tok = _FakeTok("ab</stopX")
    st = S.TextStream(tok, ["</stop"])
    sent = []
    for i in range(len(tok.chars)):
        st.add(i)
        sent.append(st.pending())
        if st.hit_stop:
            break
    assert st.hit_stop and st.text == "ab"
    assert "".join(sent) + st.final() == "ab"


def test_sampling_defaults_follow_llama_cpp():
    p = S.sampling_from({})
    assert (p.temperature, p.top_k, p.top_p, p.min_p) == (0.8, 40, 0.95, 0.05)
    p = S.sampling_from({"temperature": 0.4, "top_k": 0})
    assert p.temperature == 0.4 and p.top_k == 64
    assert S.max_new_from({"max_tokens": 256}) == 256
    assert S.max_new_from({}) == -1
    with pytest.raises(S.RequestError):
        S.stops_from({"stop": 5})


def test_text_stream_commits_preserve_text():
    text = "".join(chr(0x4E00 + (i * 7) % 500) for i in range(200)) + "END"
    tok = _FakeTok(text)
    st = S.TextStream(tok, ["END"])
    out = []
    for i in range(len(tok.chars)):
        st.add(i)
        out.append(st.pending())
        if st.hit_stop:
            break
    assert st.hit_stop and st.text == text[:-3]
    assert "".join(out) + st.final() == text[:-3]


TEMPLATE38 = (Path(__file__).parent / "data" / "qwen38_chat_template.jinja").read_text(encoding="utf-8")


def test_qwen38_template_thinking_and_effort():
    t = S.ChatTemplate(TEMPLATE38)
    msgs = [{"role": "user", "content": "hi"}]
    off = t.render(msgs, enable_thinking=False)
    assert off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and "Reasoning effort" not in off
    on = t.render(msgs, enable_thinking=True)
    assert on.endswith("<|im_start|>assistant\n<think>\n") and "Reasoning effort is set to xhigh" in on
    low = t.render(msgs, enable_thinking=True, reasoning_effort="low")
    assert "Reasoning effort is set to low" in low
    with pytest.raises(S.RequestError):
        t.render(msgs, enable_thinking=True, reasoning_effort="extreme")


def test_reasoning_split_when_the_prompt_opens_think():
    assert S.split_reasoning("step 1\nstep 2\n</think>\n\n答案", opened=True) == ("答案", "step 1\nstep 2")
    assert S.split_reasoning("still thinking", opened=True) == ("", "still thinking")
    assert S.split_reasoning("plain", opened=False) == ("plain", None)


@pytest.mark.parametrize("opened, pieces", [
    (True, ["想一", "想</th", "ink>\n", "\n答", "案"]),
    (False, ["<thi", "nk>想一想", "</think>", "\n\n答案"]),
])
def test_reasoning_router_streams_both_parts(opened, pieces):
    r = S.ReasoningRouter(opened)
    parts = [p for piece in pieces for p in r.feed(piece)] + r.flush()
    reasoning = "".join(t for k, t in parts if k == "reasoning_content")
    content = "".join(t for k, t in parts if k == "content")
    assert reasoning == "想一想" and content == "答案"


def test_reasoning_router_plain_reply():
    r = S.ReasoningRouter(False)
    parts = [p for piece in ["你", "好<", "b>"] for p in r.feed(piece)] + r.flush()
    assert [k for k, _ in parts] == ["content"] * len(parts) and "".join(t for _, t in parts) == "你好<b>"
