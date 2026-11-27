"""Long-context planning for the Ling-3.0 server: index, recall, window stability, global questions.

The planner tests use a stand-in tokenizer (2 characters per token) and template; the HTTP tests at the end use
the real Ling tokenizer + chat template and are skipped without them."""

from __future__ import annotations

import json
import os
import random
import threading
import urllib.request
from itertools import pairwise

import pytest

from deepinfer.ling3 import longctx as L


class FakeEnc:
    def __init__(self, n):
        self.ids = list(range(n))


class FakeTok:
    """2 characters per token, at least 1 per non-empty text."""

    def encode(self, text, add_special_tokens=False):
        return FakeEnc((len(text) + 1) // 2)

    def encode_batch(self, texts, add_special_tokens=False):
        return [self.encode(t) for t in texts]


def fake_render(messages, tools=None, add_generation_prompt=True):
    out = "".join(f"<role>{m['role']}</role>{m.get('content') or ''}<|role_end|>" for m in messages)
    if tools:
        out = json.dumps(tools) + out
    return out + ("<role>ASSISTANT</role>" if add_generation_prompt else "")


FILLER_ZH = ["今天天气不错，我们去河边散步吧。", "她笑着说这件事以后再谈。", "远处传来钟声，街上的人渐渐多了起来。",
             "他把信折好放进口袋，没有再说话。", "雨停了，屋檐还在滴水。", "我们聊起了小时候在乡下的日子。"]
FILLER_EN = ["The market was crowded that morning.", "She laughed and changed the subject.",
             "A bell rang somewhere across the river.", "He folded the letter and said nothing.",
             "The rain stopped but the roof kept dripping.", "We talked about the summer in the village."]


def chat(n_msgs: int, seed: int = 0, words: int = 12, system: str = "你是阿离，一位住在山间茶馆的少女。") -> list[dict]:
    rnd = random.Random(seed)
    msgs = [{"role": "system", "content": system}]
    for i in range(n_msgs):
        pool = FILLER_ZH if i % 3 else FILLER_EN
        body = " ".join(rnd.choice(pool) for _ in range(words)) + f" (第{i}段)"
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": body})
    return msgs


def lc(**kw) -> L.LongContext:
    kw.setdefault("n_ctx", 8192)
    kw.setdefault("recall", 1024)
    kw.setdefault("reserve", 1024)
    return L.LongContext(FakeTok(), **kw)


def plan_tokens(plan: L.Plan) -> int:
    return (len(fake_render(plan.messages)) + 1) // 2


# ---------------------------------------------------------------------------------------- analysis
def test_terms_mix_cjk_words_and_identifiers():
    t = L.terms("parseToolCalls 和 parse_tool_calls：钥匙藏在地砖下。鍵は床の下")
    assert t[:4] == ["parsetoolcalls", "parse", "tool", "calls"]
    assert "parse_tool_calls" in t
    assert "钥匙" in t and "地砖" in t and "钥" in t               # bigrams and single Han characters
    assert "鍵" in t and "鍵は" in t and "は" not in t                # a lone kanji, but no kana unigrams
    assert L.query_terms("Where is the key? the KEY! lantern") == ["lantern", "key"]     # last first, no stop words


def test_split_text_is_contiguous_and_breaks_at_sentences():
    text = "".join(f"第{i}句话说的是一件小事。" for i in range(300))
    pieces = L.split_text(text, 200)
    assert pieces[0][0] == 0 and pieces[-1][1] == len(text)
    assert all(a[1] == b[0] for a, b in pairwise(pieces))
    assert all(text[e - 1] == "。" for _s, e in pieces[:-1])
    assert all(e - s <= 300 for s, e in pieces)


def test_count_and_summary_questions():
    assert L.count_term("「阿离」这个名字一共出现了多少次？") == "阿离"
    assert L.count_term("「琉璃灯」这个词在我们之前的对话里一共出现了多少次？") == "琉璃灯"
    assert L.count_term("「鍵」という言葉はこの会話で何回出てきた？") == "鍵"
    assert L.count_term("茶馆出现了几次") == "茶馆"
    assert L.count_term("「鍵」は何回出てきた？") == "鍵"
    assert L.count_term('How many times does "lantern" appear in our chat?') == "lantern"
    assert L.count_term("你今天过得怎么样") is None
    assert L.wants_summary("帮我总结一下我们到目前为止的全部对话")
    assert L.wants_summary("Can you summarize the whole conversation so far?")
    assert L.wants_summary("これまでの話をまとめて")
    assert not L.wants_summary("总结一下这段代码的作用")


# ---------------------------------------------------------------------------------------- index
def test_sync_is_incremental_and_follows_edits():
    conv = L.Conversation(None, lambda xs: [max(1, len(x) // 2) for x in xs], chunk_tokens=64)
    msgs = chat(40)
    msgs[9]["content"] = "顺便说一句，我把备用钥匙藏在了第三块松动的地砖下面。"
    toks = conv.sync(msgs, 1)
    assert len(toks) == 40 and conv.n_chunks >= 40
    assert conv.search("备用钥匙藏在哪", 3)[0][0].pos == 9
    n0 = conv.n_chunks
    more = msgs + [{"role": "user", "content": "The spare lantern is hidden behind the blue door."}]
    conv.sync(more, 1)
    assert conv.n_chunks == n0 + 1
    assert conv.search("where is the lantern hidden", 3)[0][0].pos == 41
    edited = [dict(m) for m in more]
    edited[9]["content"] = "我没有藏任何东西。"                      # history rewritten from message 9 on
    conv.sync(edited, 1)
    hits = conv.search("备用钥匙藏在哪 地砖", 5)
    assert all(h.pos != 9 or "地砖" not in conv.chunk_text(h) for h, _ in hits)
    assert conv.search("where is the lantern hidden", 3)[0][0].pos == 41


def test_index_persists_on_disk(tmp_path):
    p = str(tmp_path / "c.sqlite")
    count = lambda xs: [max(1, len(x) // 2) for x in xs]
    msgs = chat(30)
    msgs[7]["content"] = "The vault code is written inside the cover of the green atlas."
    a = L.Conversation(p, count)
    a.sync(msgs, 1)
    a.con.close()
    b = L.Conversation(p, count)
    assert b.n_chunks > 0 and len(b.msgs) == 30
    b.sync(msgs, 1)                                              # nothing new to index
    assert b.search("vault code atlas", 2)[0][0].pos == 7


# ---------------------------------------------------------------------------------------- planning
def test_short_conversations_are_left_alone():
    assert lc().prepare(chat(6), None, fake_render) is None


def test_window_is_bounded_and_keeps_system_and_last_turn():
    m = lc()
    msgs = chat(600)
    plan = m.prepare(msgs, None, fake_render)
    assert plan is not None
    assert plan.messages[0] == msgs[0]
    assert plan.messages[-1] == msgs[-1]
    assert plan_tokens(plan) <= m.window
    assert plan.info["archived_messages"] > 0 and plan.info["total_tokens"] > 8192
    assert plan.messages[1]["role"] == "system" and "600" not in plan.messages[1]["content"]
    k = plan.checkpoint_msgs                    # system prompt; before and after the last user message
    assert len(k) == 3 and k[0] == 1 and k[2] == k[1] + 1
    assert plan.messages[k[1]] == msgs[-2] and msgs[-2]["role"] == "user"


def test_window_start_moves_in_steps():
    m = lc()
    msgs = chat(1200)
    starts = []
    for n in range(400, 1201, 2):                                 # one user + one assistant message per turn
        conv_msgs = msgs[:n + 1]
        plan = m.prepare(conv_msgs, None, fake_render)
        starts.append(plan.info["window_start"])
    changes = sum(a != b for a, b in pairwise(starts))
    assert changes <= len(starts) // 8, (changes, len(starts))
    assert all(b >= a for a, b in pairwise(starts))


def test_recall_brings_back_an_old_fact_in_each_language():
    m = lc()
    for fact, question, lang in (
        ("顺便说一句，我把备用钥匙藏在了第三块松动的地砖下面，别告诉别人。", "你还记得我把备用钥匙藏在哪里了吗？", "zh"),
        ("ところで、予備の鍵は三番目の緩んだ床タイルの下に隠しておいたよ。", "予備の鍵、どこに隠したか覚えてる？", "ja"),
        ("By the way, I hid the spare key under the third loose floor tile.", "Do you remember where I hid the spare key?", "en"),
    ):
        msgs = chat(800, seed=hash(lang) % 1000)
        msgs[37] = {"role": "user", "content": fact}
        msgs.append({"role": "user", "content": question})
        plan = m.prepare(msgs, None, fake_render)
        recalled = [r["msg"] for r in plan.info["recalled"]]
        assert 37 in recalled, (lang, recalled)
        note = plan.messages[plan.checkpoint_msgs[-1]]
        assert note["role"] == "system" and fact in note["content"]
        assert plan_tokens(plan) <= m.window


def test_count_question_is_exact_over_everything():
    m = lc()
    msgs = chat(500)
    for i in (3, 77, 401):
        msgs[i] = {"role": "user", "content": f"灯笼又出现了，这是第{i}次提起灯笼。"}
    msgs.append({"role": "user", "content": "「灯笼」这个词一共出现了多少次？"})
    plan = m.prepare(msgs, None, fake_render)
    g = plan.info["global"]
    assert g["kind"] == "count" and g["term"] == "灯笼" and g["count"] == 6     # 2 per planted message, not the question
    assert "共出现 6 次" in plan.messages[plan.checkpoint_msgs[-1]]["content"]


def test_summary_question_gets_excerpts_across_the_archive():
    m = lc()
    msgs = chat(900)
    msgs.append({"role": "user", "content": "帮我总结一下我们到目前为止的全部对话。"})
    plan = m.prepare(msgs, None, fake_render)
    assert plan.info["global"]["kind"] == "summary"
    note = plan.messages[plan.checkpoint_msgs[-1]]["content"]
    nums = [int(x) for x in __import__("re").findall(r"#(\d+) ", note)]
    assert len(nums) >= 4 and min(nums) < 100 and max(nums) > plan.info["window_start"] * 0.7


def test_over_long_message_is_elided_and_its_middle_recalled():
    m = lc()
    doc = "".join(f"第{i}节。" + "这一节讲的是山间的茶馆和往来的旅人。" * 3 for i in range(3000))
    needle = "密码本藏在钟楼顶层第七根横梁的暗格里。"
    cut = len(doc) // 2
    doc = doc[:cut] + needle + doc[cut:]
    msgs = [{"role": "system", "content": "你是一个读书助手。"},
            {"role": "user", "content": doc + "\n\n问题：密码本藏在哪里？"}]
    plan = m.prepare(msgs, None, fake_render)
    body = plan.messages[1]["content"]
    assert body.startswith("第0节") and body.endswith("问题：密码本藏在哪里？")
    assert "已存入长上下文索引" in body and needle not in body
    assert plan_tokens(plan) <= m.window
    note = plan.messages[2]
    assert note["role"] == "system" and needle in note["content"]


def test_agent_mode_offers_context_tools_that_work():
    m = lc()
    msgs = chat(700)
    msgs[50] = {"role": "tool", "content": "def load_config(path):\n    return json.load(open(path))  # CONFIG_MAGIC = 4471"}
    msgs.append({"role": "user", "content": "继续"})
    tools = [{"type": "function", "function": {"name": "read_file", "description": "read", "parameters": {}}}]
    plan = m.prepare(msgs, tools, fake_render, agent=True)
    assert {t["function"]["name"] for t in plan.tools} == {"context_search", "context_read"}
    found = plan.run_tool("context_search", {"query": "load_config CONFIG_MAGIC"})
    assert "#50" in found and "chunk" in found
    cid = int(found.split("[chunk ")[1].split("]")[0])
    assert "4471" in plan.run_tool("context_read", {"chunk": cid})
    assert plan.run_tool("web_search", {"query": "x"}) is None


def test_recall_is_reused_within_a_turn():
    m = lc()
    msgs = chat(600)
    msgs[20] = {"role": "user", "content": "我们约好下个月十五号在旧码头见面。"}
    msgs.append({"role": "user", "content": "我们约好在哪里见面来着？"})
    p1 = m.prepare(msgs, None, fake_render)
    step = msgs + [{"role": "assistant", "content": "让我想想。"}, {"role": "tool", "content": "ok"}]
    p2 = m.prepare(step, None, fake_render)
    k1, k2 = p1.checkpoint_msgs[-1], p2.checkpoint_msgs[-1]
    assert p1.messages[:k1 + 1] == p2.messages[:k2 + 1]         # same prefix and the same recall note


# ---------------------------------------------------------------------------------------- HTTP (real template)
META = os.environ.get("LING3_META", "/root/autodl-tmp/mimicat2/meta/ling3-flash")


class RecordingRuntime:
    def __init__(self, tok, scripts):
        self.tok, self.scripts, self.prompts, self.checkpoints = tok, list(scripts), [], []

    def generate(self, prompt_ids, params, *, max_new_tokens=256, stop_ids=(), on_token=None, speculative=True,
                 checkpoints=()):
        from deepinfer.ling3.runtime import GenerationStats
        self.prompts.append(list(prompt_ids))
        self.checkpoints.append(list(checkpoints))
        full = self.tok.encode(self.scripts.pop(0), add_special_tokens=False).ids
        ids = full[:max_new_tokens]
        out = []
        for t in ids:
            out.append(t)
            if on_token is not None and on_token(t) is False:
                break
        return out, GenerationStats(prompt_tokens=len(prompt_ids), completion_tokens=len(out), decode_s=0.01,
                                    finish_reason="length" if len(full) > len(ids) else "stop")


@pytest.fixture()
def server():
    if not os.path.isfile(os.path.join(META, "tokenizer.json")):
        pytest.skip("Ling tokenizer not available")
    from tokenizers import Tokenizer

    from deepinfer.ling3 import server as S
    started = []

    def start(scripts, ctx=8192, extra=()):
        args = S.build_parser().parse_args(["-m", META, "--port", "0", "-c", str(ctx), "--longctx-recall", "1024",
                                            "--longctx-reserve", "1024", *extra])
        S.STATE = S.State(args)
        tok = Tokenizer.from_file(os.path.join(META, "tokenizer.json"))
        rt = RecordingRuntime(tok, scripts)
        S.STATE.load(runtime=rt)
        httpd = S._Server(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}", rt, tok
    yield start
    for h in started:
        h.shutdown()


def post(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def test_http_long_conversation_is_windowed_with_recall(server):
    url, rt, tok = server(["记得，在第三块松动的地砖下面。"])
    msgs = chat(900)
    msgs[37] = {"role": "user", "content": "顺便说一句，我把备用钥匙藏在了第三块松动的地砖下面，别告诉别人。"}
    msgs.append({"role": "user", "content": "你还记得我把备用钥匙藏在哪里了吗？"})
    out = post(url, {"messages": msgs, "max_tokens": 64})
    assert out["choices"][0]["message"]["content"] == "记得，在第三块松动的地砖下面。"
    info = out["timings"]["longctx"]
    assert 37 in [r["msg"] for r in info["recalled"]] and info["total_tokens"] > 8192
    prompt = tok.decode(rt.prompts[0], skip_special_tokens=False)
    assert len(rt.prompts[0]) <= 8192 - 1024
    assert "第三块松动的地砖" in prompt and "你还记得我把备用钥匙藏在哪里了吗？" in prompt
    cps = rt.checkpoints[0]
    assert len(cps) == 3 and 0 < cps[0] < cps[1] < cps[2] < len(rt.prompts[0])
    head = tok.decode(rt.prompts[0][:cps[2]], skip_special_tokens=False)
    assert tok.decode(rt.prompts[0][:cps[1]], skip_special_tokens=False).endswith("<|role_end|>")
    assert head.endswith("你还记得我把备用钥匙藏在哪里了吗？<|role_end|>")
    stats = json.load(urllib.request.urlopen(url + "/stats"))
    assert stats["n_ctx"] == 8192 and stats["n_ctx_long"] == 10_000_000


def test_http_agent_mode_runs_context_search_server_side(server):
    call = "<tool_call>context_search\n<arg_key>query</arg_key>\n<arg_value>load_config CONFIG_MAGIC</arg_value>\n</tool_call>"
    url, rt, tok = server([call, "CONFIG_MAGIC 是 4471。"])
    msgs = chat(900)
    msgs[50] = {"role": "user", "content": "def load_config(path):\n    return json.load(open(path))  # CONFIG_MAGIC = 4471"}
    msgs.append({"role": "user", "content": "继续"})
    tools = [{"type": "function", "function": {"name": "read_file", "description": "read a file",
                                               "parameters": {"type": "object", "properties": {
                                                   "path": {"type": "string"}}}}}]
    out = post(url, {"messages": msgs, "tools": tools, "max_tokens": 64})
    assert out["choices"][0]["message"]["content"] == "CONFIG_MAGIC 是 4471。"
    assert out["choices"][0]["finish_reason"] == "stop"
    second = tok.decode(rt.prompts[1], skip_special_tokens=False)
    assert "<tool_response>" in second and "4471" in second.split("<tool_response>")[-1]


def test_http_short_requests_unchanged(server):
    url, rt, tok = server(["你好呀", "我是 MimiCat。"])
    out = post(url, {"messages": [{"role": "user", "content": "你好"}], "max_tokens": 16})
    assert out["choices"][0]["message"]["content"] == "你好呀"
    assert "longctx" not in out["timings"] and rt.checkpoints[0] == []
    assert "MimiCat" not in tok.decode(rt.prompts[0], skip_special_tokens=False)     # no system prompt added
    post(url, {"messages": [{"role": "system", "content": "你是阿离。"}, {"role": "user", "content": "你是谁？"}],
               "max_tokens": 16})
    sys_ids = rt.checkpoints[1]                                    # the system prompt's end is checkpointed
    assert len(sys_ids) == 1 and tok.decode(rt.prompts[1][:sys_ids[0]], skip_special_tokens=False).endswith(
        "<|role_end|>")


def test_http_thinking_budget_closes_reasoning(server):
    url, rt, tok = server(["想" * 40, "答案是四十二。", "短短地想一下</think>\n\n直接答。"])
    body = {"messages": [{"role": "user", "content": "问题"}], "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": True}, "thinking_budget": 8}
    out = post(url, body)
    msg = out["choices"][0]["message"]
    assert msg["content"] == "答案是四十二。" and out["choices"][0]["finish_reason"] == "stop"
    assert set(msg["reasoning_content"]) == {"想"} and len(tok.encode(msg["reasoning_content"]).ids) <= 8
    assert tok.decode(rt.prompts[1], skip_special_tokens=False).endswith("\n</think>\n\n")
    assert out["timings"]["thinking_budget_hit"] == 8
    out = post(url, dict(body, thinking_budget=32))              # reasoning that ends in time is left alone
    assert out["choices"][0]["message"]["content"] == "直接答。" and "thinking_budget_hit" not in out["timings"]
    assert len(rt.prompts) == 3


def test_http_default_system_prompt(server):
    url, rt, tok = server(["我是 MimiCat。", "ok"], extra=("--default-system",))
    post(url, {"messages": [{"role": "user", "content": "你是谁？"}], "max_tokens": 16})
    assert "你是MimiCat，一个中英日三语的对话模型" in tok.decode(rt.prompts[0], skip_special_tokens=False)
    post(url, {"messages": [{"role": "system", "content": "你是阿离。"}, {"role": "user", "content": "你是谁？"}],
               "max_tokens": 16})
    assert "MimiCat" not in tok.decode(rt.prompts[1], skip_special_tokens=False)     # a client's own prompt wins


def test_recall_keeps_question_hits_when_the_last_reply_matches_strongly():
    """Regression (10M dry run): a long last reply matched its archived copies so strongly that a shared
    strength cut dropped the question's own hits.  Duplicates of one text are also shown once."""
    m = lc()
    msgs = chat(800)
    article = "エフエムむさしのは東京都武蔵野市に本社を置くコミュニティ放送局で、武蔵野市・三鷹市などを放送区域とする。" * 6
    for i in (101, 303, 505):
        msgs[i] = {"role": "assistant", "content": article}
    msgs[37] = {"role": "user", "content": "Note for later: the password for the archive room is BLUE-HERON-4471."}
    msgs[-1] = {"role": "assistant", "content": article}
    msgs.append({"role": "user", "content": "What was the password for the archive room again?"})
    plan = m.prepare(msgs, None, fake_render)
    recalled = [r["msg"] for r in plan.info["recalled"]]
    assert 37 in recalled
    assert sum(p in (101, 303, 505) for p in recalled) <= 1
