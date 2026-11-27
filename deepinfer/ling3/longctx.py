"""Transparent long context for the Ling-3.0 (MimiCat) server: conversations and documents up to 10M tokens.

Ling-3.0-flash has a 256K-token window, but on one accelerator it is prefill time, not memory, that bounds how
much a request can attend to: every new prompt token is a forward pass through 124B parameters.  So a request
whose prompt does not fit the context is answered from a rebuilt prompt of at most ``window`` tokens:

* **near window** - the leading system prompt, a short note on what was archived, and the latest messages.
  The window start only moves in steps of half its budget, so for many turns in a row the prompt prefix stays
  identical and the runtime's prefix cache keeps working (only the new turn is prefilled);
* **archive** - every message after the system prompt is cut into chunks of about ``chunk_tokens`` and indexed
  once, when it is first seen (SQLite FTS5 over CJK bigrams + Han characters, Porter-stemmed words and
  identifier parts; BM25).  The index is kept per conversation, updated incrementally, truncated on an edit;
* **recall** - chunks that the window does not show and that match the latest user message (and, at half
  weight, the reply before it) go into a system note right after that message, in chronological order;
* **global questions** - "how many times does X appear" is counted exactly over the full text, and requests
  to summarise the whole conversation get excerpts spread evenly over the archive;
* **tools** - when the request has tools (agent mode) the model also gets ``context_search`` and
  ``context_read`` and can look things up itself; the server runs them like ``web_search``.

What this does not do: attend to all 10M tokens at once.  A question whose evidence shares no words with it
(implicit, long-range reasoning) can miss what full attention would have seen.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from collections.abc import Callable, Sequence

TOKENIZE = "porter unicode61 tokenchars '_'"

# ------------------------------------------------------------------------------------------------ analysis
_HAN = "㐀-䶿一-鿿豈-﫿"
_RUN = re.compile(f"[{_HAN}぀-ヿㇰ-ㇿ가-힯]+|[A-Za-z0-9_]+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_STOP = frozenset(
    "a an and are as at be but by can could did do does for from had has have he her him his how i if in into "
    "is it its me my no not of on or our she so than that the their them then there these they this those to "
    "us was we were what when where which who whom why will with would you your".split())


def _is_han(ch: str) -> bool:
    return "一" <= ch <= "鿿" or "㐀" <= ch <= "䶿" or "豈" <= ch <= "﫿"


def terms(text: str) -> list[str]:
    """Index terms of ``text``: CJK runs as overlapping bigrams plus single Han characters (a lone kanji like
    鍵 is a word in Japanese), words lower-cased, identifiers also as their snake_case / camelCase parts."""
    out: list[str] = []
    for m in _RUN.finditer(text):
        w = m.group()
        if w[0].isascii():
            out.append(w.lower())
            if "_" in w or (not w.islower() and not w.isupper() and not w.isdigit()):
                parts = [p for seg in w.split("_") for p in _CAMEL.findall(seg)]
                if len(parts) > 1:
                    out.extend(p.lower() for p in parts)
        elif len(w) == 1:
            out.append(w)
        else:
            out.extend(w[i:i + 2] for i in range(len(w) - 1))
            out.extend(ch for ch in w if _is_han(ch))
    return out


def query_terms(text: str, limit: int = 160) -> list[str]:
    """Distinct search terms of a question, the last ones first (the question usually ends the message);
    stop words and single Latin letters are dropped."""
    seen: dict[str, None] = {}
    for t in reversed(terms(text)):
        if t in _STOP or (len(t) == 1 and t.isascii() and not t.isdigit()):
            continue
        seen.setdefault(t)
        if len(seen) >= limit:
            break
    return list(seen)


_BREAKS = ("\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", "；", "; ", "，", ", ", "、", " ")


def split_text(text: str, target_chars: float) -> list[tuple[int, int]]:
    """Contiguous ``[start, end)`` pieces covering ``text``, about ``target_chars`` long, each ending at the
    strongest break (paragraph, line, sentence, clause, space) in the second half of its span."""
    n = len(text)
    target = max(16, int(target_chars))
    out: list[tuple[int, int]] = []
    start = 0
    while n - start > target * 3 // 2:
        lo, hi = start + target // 2, start + target
        cut = -1
        for b in _BREAKS:
            k = text.rfind(b, lo, hi)
            if k >= 0:
                cut = k + len(b)
                break
        if cut <= start:
            cut = hi
        out.append((start, cut))
        start = cut
    out.append((start, n))
    return out


def message_text(m: dict) -> str:
    """What of a message is indexed and shown: its content, then its tool calls as ``name(arguments)``."""
    parts = [m.get("content") or ""]
    for tc in m.get("tool_calls") or []:
        parts.append(f"{tc.get('name', '')}({json.dumps(tc.get('arguments', {}), ensure_ascii=False)})")
    return "\n".join(p for p in parts if p)


def message_hash(m: dict) -> str:
    key = [m.get("role"), m.get("content") or "", m.get("reasoning_content") or "", m.get("tool_calls") or [],
           m.get("name") or "", m.get("tool_call_id") or ""]
    return hashlib.sha1(json.dumps(key, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def detect_lang(text: str) -> str:
    if re.search("[぀-ヿ]", text):
        return "ja"
    if re.search(f"[{_HAN}]", text):
        return "zh"
    return "en"


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 10_000:
        return f"{n / 1e3:.0f}K"
    return str(n)


# ------------------------------------------------------------------------------------------------ texts
TEXTS = {
    "zh": {"note": "[长上下文] 本对话更早的 {msgs} 条消息（约 {tokens} tokens）已存入记忆索引，不在下面的对话里；"
                   "与当前消息相关的部分会以「检索到的较早内容」系统消息提供。",
           "recall": "[长上下文 · 检索到的较早内容] 以下片段来自本对话更早的部分（按时间顺序，#后为消息序号），仅在相关时使用：",
           "count": "[长上下文 · 精确统计] 在全部 {msgs} 条消息中，「{term}」共出现 {n} 次（用户 {nu} 次，你 {na} 次，其他 {no} 次）{where}。",
           "where": "，首次在 #{first}，最后在 #{last}",
           "summary": "[长上下文 · 全文摘录] 以下摘录按时间均匀覆盖本对话被归档的全部 {msgs} 条消息，可据此概括全文：",
           "elided": "\n[……此消息中间约 {tokens} tokens 已存入长上下文索引，需要时可检索……]\n",
           "user": "用户", "assistant": "你", "tool": "工具结果", "system": "系统"},
    "ja": {"note": "[長文脈] この会話の以前の {msgs} 件のメッセージ（約 {tokens} トークン）は記憶インデックスに保存され、"
                   "以下の会話には含まれていません。関連する部分は「検索された過去の内容」システムメッセージで提供されます。",
           "recall": "[長文脈 · 検索された過去の内容] 以下はこの会話の以前の部分からの抜粋です（時系列順、# はメッセージ番号）。関連する場合のみ使ってください：",
           "count": "[長文脈 · 正確な集計] 全 {msgs} 件のメッセージ中、「{term}」は合計 {n} 回出現（ユーザー {nu} 回、あなた {na} 回、その他 {no} 回）{where}。",
           "where": "。最初は #{first}、最後は #{last}",
           "summary": "[長文脈 · 全体の抜粋] 以下の抜粋は、アーカイブされた {msgs} 件のメッセージ全体を時系列で均等にカバーしています：",
           "elided": "\n[……このメッセージの中間部分 約 {tokens} トークンは長文脈インデックスに保存されています……]\n",
           "user": "ユーザー", "assistant": "あなた", "tool": "ツール結果", "system": "システム"},
    "en": {"note": "[Long context] The {msgs} earlier messages of this conversation (about {tokens} tokens) are stored "
                   "in a memory index and are not shown below; parts relevant to the current message are provided "
                   "in a 'recalled earlier content' system message.",
           "recall": "[Long context - recalled earlier content] Excerpts from earlier in this conversation (chronological, "
                     "# = message number); use them only where relevant:",
           "count": "[Long context - exact count] Across all {msgs} messages, \"{term}\" occurs {n} times (user {nu}, "
                    "you {na}, other {no}){where}.",
           "where": "; first in #{first}, last in #{last}",
           "summary": "[Long context - whole-conversation excerpts] These excerpts cover all {msgs} archived messages "
                      "evenly, in order:",
           "elided": "\n[... about {tokens} tokens from the middle of this message are stored in the long-context "
                     "index ...]\n",
           "user": "User", "assistant": "You", "tool": "Tool result", "system": "System"},
}

CONTEXT_TOOLS = [
    {"type": "function", "function": {
        "name": "context_search",
        "description": "Search the earlier, archived part of this conversation (messages, documents, tool outputs "
                       "that are no longer shown) by keywords. Returns numbered chunks with message numbers.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "keywords or a phrase, in the language of the text"},
            "limit": {"type": "integer", "description": "how many chunks to return (default 8, max 20)"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "context_read",
        "description": "Read archived chunks in full, starting at a chunk id returned by context_search.",
        "parameters": {"type": "object", "properties": {
            "chunk": {"type": "integer", "description": "chunk id"},
            "count": {"type": "integer", "description": "how many consecutive chunks (default 1, max 4)"}},
            "required": ["chunk"]}}},
]
CONTEXT_TOOL_NAMES = frozenset(t["function"]["name"] for t in CONTEXT_TOOLS)


# ------------------------------------------------------------------------------------------------ index
@dataclass
class MsgInfo:
    hash: str
    role: str
    tokens: int
    chars: int


@dataclass
class Chunk:
    cid: int
    pos: int
    part: int
    start: int
    end: int
    tokens: int


class Conversation:
    """One conversation's archive: message facts, chunk spans and a contentless FTS5 index in one SQLite file.

    Positions are message indices of the request; the leading system prompt (``base`` = 1) is not archived,
    so a client that rewrites its system prompt every turn does not invalidate the index."""

    def __init__(self, path: str | None, count_tokens: Callable[[list[str]], list[int]], chunk_tokens: int = 512):
        self.path, self.count_tokens, self.chunk_tokens = path, count_tokens, chunk_tokens
        self.lock = threading.Lock()
        self.con = sqlite3.connect(path or ":memory:", check_same_thread=False)
        self.con.execute("PRAGMA journal_mode=WAL" if path else "PRAGMA journal_mode=MEMORY")
        self.con.execute("PRAGMA synchronous=NORMAL")
        self.con.executescript(f"""
            CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS msgs(pos INTEGER PRIMARY KEY, hash TEXT NOT NULL, role TEXT,
                                            tokens INTEGER, chars INTEGER, body TEXT);
            CREATE TABLE IF NOT EXISTS chunks(cid INTEGER PRIMARY KEY, pos INTEGER, part INTEGER, start INTEGER,
                                              end INTEGER, tokens INTEGER);
            CREATE INDEX IF NOT EXISTS chunks_pos ON chunks(pos);
            CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(terms, content='', tokenize="{TOKENIZE}");
            CREATE VIRTUAL TABLE IF NOT EXISTS vocab USING fts5vocab(fts, 'row');
            CREATE VIRTUAL TABLE IF NOT EXISTS temp.qs USING fts5(t, tokenize="{TOKENIZE}");
            CREATE VIRTUAL TABLE IF NOT EXISTS temp.qsv USING fts5vocab(temp, qs, 'instance');
        """)
        row = self.con.execute("SELECT v FROM meta WHERE k = 'base'").fetchone()
        self.base = int(row[0]) if row else -1
        self.msgs: dict[int, MsgInfo] = {}
        self.chunks: dict[int, list[Chunk]] = {}
        for r in self.con.execute("SELECT pos, hash, role, tokens, chars FROM msgs ORDER BY pos"):
            self.msgs[r[0]] = MsgInfo(*r[1:])
        for c in self.con.execute("SELECT cid, pos, part, start, end, tokens FROM chunks ORDER BY cid"):
            self.chunks.setdefault(c[1], []).append(Chunk(*c))
        self.n_chunks = sum(len(v) for v in self.chunks.values())
        self.next_cid = 1 + (self.con.execute("SELECT max(cid) FROM chunks").fetchone()[0] or 0)
        self.recall_cache: OrderedDict = OrderedDict()
        self.used = time.time()

    # -------------------------------------------------------------------------------------------- update
    def _truncate(self, p: int) -> None:
        """Forget messages from position ``p`` on (an edited or branched history)."""
        dead = [ch for q in sorted(self.chunks) if q >= p for ch in self.chunks[q]]
        if dead:
            bodies = {q: self.text_of(q) for q in {ch.pos for ch in dead}}
            self.con.executemany("INSERT INTO fts(fts, rowid, terms) VALUES ('delete', ?, ?)",
                                 [(ch.cid, " ".join(terms(bodies[ch.pos][ch.start:ch.end]))) for ch in dead])
        self.con.execute("DELETE FROM chunks WHERE pos >= ?", (p,))
        self.con.execute("DELETE FROM msgs WHERE pos >= ?", (p,))
        self.con.commit()
        for q in [q for q in self.msgs if q >= p]:
            del self.msgs[q]
        for q in [q for q in self.chunks if q >= p]:
            self.n_chunks -= len(self.chunks.pop(q))
        self.recall_cache.clear()

    def sync(self, messages: Sequence[dict], base: int) -> list[int]:
        """Bring the archive in line with ``messages[base:]`` (append new messages, truncate at the first edit)
        and return the token count of each of them (content + reasoning + tool calls + 6 for the markup)."""
        if base != self.base:
            self._truncate(0)
            self.base = base
            self.con.execute("INSERT OR REPLACE INTO meta VALUES ('base', ?)", (str(base),))
        hashes = {i: message_hash(messages[i]) for i in range(base, len(messages))}
        p = base
        while p < len(messages) and p in self.msgs and self.msgs[p].hash == hashes[p]:
            p += 1
        if any(q >= p for q in self.msgs):
            self._truncate(p)
        if p < len(messages):
            self._append(messages, p, hashes)
        self.used = time.time()
        return [self.msgs[i].tokens for i in range(base, len(messages))]

    def _append(self, messages: Sequence[dict], p: int, hashes: dict[int, str]) -> None:
        new = list(range(p, len(messages)))
        texts = [message_text(messages[i]) for i in new]
        reasons = [messages[i].get("reasoning_content") or "" for i in new]
        counts = _batched(self.count_tokens, texts)
        rcounts = _batched(self.count_tokens, [r for r in reasons if r])
        rit = iter(rcounts)
        rows, crow, frow = [], [], []
        for i, text, r, c in zip(new, texts, reasons, counts):
            m = messages[i]
            tok = c + (next(rit) if r else 0) + 6
            self.msgs[i] = MsgInfo(hashes[i], m.get("role", ""), tok, len(text))
            rows.append((i, hashes[i], m.get("role", ""), tok, len(text), text))
            pieces = split_text(text, self.chunk_tokens * max(len(text) / max(c, 1), 0.5)) if text else []
            lst = self.chunks.setdefault(i, [])
            for part, (s, e) in enumerate(pieces):
                ch = Chunk(self.next_cid, i, part, s, e, max(1, round(c * (e - s) / max(len(text), 1))))
                self.next_cid += 1
                lst.append(ch)
                crow.append((ch.cid, i, part, s, e, ch.tokens))
                frow.append((ch.cid, " ".join(terms(text[s:e]))))
            self.n_chunks += len(pieces)
        self.con.executemany("INSERT INTO msgs VALUES (?, ?, ?, ?, ?, ?)", rows)
        self.con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)", crow)
        self.con.executemany("INSERT INTO fts(rowid, terms) VALUES (?, ?)", frow)
        self.con.commit()
        self.recall_cache.clear()

    # -------------------------------------------------------------------------------------------- read
    def text_of(self, pos: int) -> str:
        row = self.con.execute("SELECT body FROM msgs WHERE pos = ?", (pos,)).fetchone()
        return row[0] if row else ""

    def chunk_text(self, ch: Chunk) -> str:
        row = self.con.execute("SELECT substr(body, ?, ?) FROM msgs WHERE pos = ?",
                               (ch.start + 1, ch.end - ch.start, ch.pos)).fetchone()
        return row[0] if row else ""

    def chunk(self, cid: int) -> Chunk | None:
        row = self.con.execute("SELECT cid, pos, part, start, end, tokens FROM chunks WHERE cid = ?", (cid,)).fetchone()
        return Chunk(*row) if row else None

    def _stems(self, ts: Sequence[str]) -> list[str]:
        """Each term as the index stores it (FTS5's own tokenizer, so stemming always agrees with the index)."""
        self.con.execute("DELETE FROM temp.qs")
        self.con.executemany("INSERT INTO temp.qs(rowid, t) VALUES (?, ?)", [(i + 1, t) for i, t in enumerate(ts)])
        got: dict[int, str] = {}
        for doc, term in self.con.execute("SELECT doc, term FROM temp.qsv"):
            got.setdefault(doc, term)
        return [got.get(i + 1, t) for i, t in enumerate(ts)]

    def search(self, text: str, limit: int, visible: Callable[[Chunk], bool] | None = None,
               max_terms: int = 40) -> list[tuple[Chunk, float]]:
        """BM25 top chunks for ``text`` that are not ``visible``, as (chunk, strength): strength is the summed
        idf of the distinct query terms the chunk contains."""
        qt = query_terms(text)
        if not qt or not self.n_chunks:
            return []
        n = self.n_chunks
        idf: dict[str, tuple[float, str]] = {}                 # stem -> (idf, a surface form)
        for t, s in zip(qt, self._stems(qt)):
            if s in idf:
                continue
            row = self.con.execute("SELECT doc FROM vocab WHERE term = ?", (s,)).fetchone()
            if row and row[0] and row[0] < 0.6 * n + 1:
                idf[s] = (math.log((n - row[0] + 0.5) / (row[0] + 0.5) + 1.0), t)
        keep = sorted(idf, key=lambda s: -idf[s][0])[:max_terms]
        if not keep:
            return []
        match = " OR ".join('"' + idf[s][1] + '"' for s in keep)
        rows = self.con.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?",
                                (match, max(limit * 8, 64))).fetchall()
        cands = []
        for (cid,) in rows:
            ch = self.chunk(cid)
            if ch is not None and not (visible is not None and visible(ch)):
                cands.append(ch)
            if len(cands) >= limit:
                break
        if not cands:
            return []
        ids = ",".join(str(ch.cid) for ch in cands)
        strength = dict.fromkeys((ch.cid for ch in cands), 0.0)
        for s in keep:
            for (cid,) in self.con.execute(f"SELECT rowid FROM fts WHERE fts MATCH ? AND rowid IN ({ids})",
                                           ('"' + idf[s][1] + '"',)):
                strength[cid] += idf[s][0]
        return [(ch, strength[ch.cid]) for ch in cands]

    def recall(self, query: str, context: str, budget: int, visible: Callable[[Chunk], bool]) -> list[Chunk]:
        """Chunks worth showing for ``query`` (the latest user message) and, at half weight, ``context`` (the
        reply before it): each search keeps the hits whose strength is at least 30% of its own best (a long
        reply matches far more terms than a short question, so one shared cut would drop the question's hits),
        then reciprocal-rank fusion orders them, duplicates of the same text are dropped and ``budget`` filled."""
        absolute = min(4.0, 0.6 * math.log(self.n_chunks + 1))
        fused: dict[int, list] = {}
        for w, hits in ((1.0, self.search(query, 40, visible)),
                        (0.5, self.search(context, 20, visible) if context.strip() else [])):
            if not hits:
                continue
            floor = max(absolute, 0.3 * max(s for _ch, s in hits))
            for r, (ch, strength) in enumerate(hits):
                if strength >= floor:
                    e = fused.setdefault(ch.cid, [ch, 0.0])
                    e[1] += w / (20 + r)
        picked, used, seen = [], 0, set()
        for ch, _f in sorted(fused.values(), key=lambda e: -e[1]):
            if used + ch.tokens > budget:
                continue
            h = hashlib.sha1(self.chunk_text(ch).strip().encode()).digest()
            if h in seen:
                continue
            seen.add(h)
            picked.append(ch)
            used += ch.tokens
        return sorted(picked, key=lambda c: (c.pos, c.part))


def _batched(fn: Callable[[list[str]], list[int]], texts: list[str], max_chars: int = 4_000_000) -> list[int]:
    out, batch, size = [], [], 0
    for t in texts:
        if batch and size + len(t) > max_chars:
            out += fn(batch)
            batch, size = [], 0
        batch.append(t)
        size += len(t)
    if batch:
        out += fn(batch)
    return out


# ------------------------------------------------------------------------------------------------ questions
_Q = "[「“\"『'‘`]"
_QE = "[」”\"』'’`]"
_COUNT = [re.compile(p) for p in (            # quoted terms first; up to 24 characters may sit between term and verb
    _Q + r"([^」”\"』'’`\n]{1,40})" + _QE + r"[^「」“”\"『』\n？?]{0,24}?"
    r"(?:出现|提到|提及|说|用|写)(?:了|过)?\s*(?:多少|几)",
    r"(?:出现|提到|提及)(?:了|过)?\s*(?:多少|几)次\s*" + _Q + r"([^」”\"』'’`\n]{1,40})" + _QE,
    _Q + r"([^」”\"』'’`\n]{1,40})" + _QE + r"[^「」“”\"『』\n？?]{0,24}?(?:何回|何度|いくつ)",
    r"(?i)how many times (?:does|did|do|is|was|were|has|have)?\s*(?:the (?:word|name|phrase|term) )?" + _Q + "?"
    r"([^\"'`”’?\n]{1,40}?)" + _QE + r"?\s+(?:appear|occur|come up|get mentioned|mentioned|show up|been used|used|said)",
    r"(?i)(?:count|number of) (?:the )?(?:occurrences|mentions) of " + _Q + r"?([^\"'`”’?\n]{1,40}?)" + _QE + r"?(?:\?|$|\s)",
    r"([^\s，。！？、「」“”\"]{1,8}?)(?:这个词|这个字|这个名字|一词)?(?:一共|总共|共)?(?:出现|提到|提及)(?:了|过)?(?:多少|几)次",
)]
_SUMMARY = re.compile(r"(?i)(总结|概括|梳理|回顾|复盘|摘要|要約|まとめ|振り返|summari[sz]e|summary|recap|overview|tl;dr)")
_WHOLE = re.compile(r"(?i)(全文|全部|整个|所有|整段|整本|整篇|一路|至今|到目前|从头|迄今|全体|これまで|今まで|最初から|全部の|"
                    r"whole|entire|everything|all of|so far|from the (?:start|beginning)|the conversation|our chat)")


def count_term(question: str) -> str | None:
    """The literal a "how many times does X appear" question asks about, if it is one."""
    q = question[-600:]
    for p in _COUNT:
        m = p.search(q)
        if m:
            term = m.group(1).strip().strip("\"'`“”‘’「」『』")
            if term and term.lower() not in _STOP and term not in ("这", "那", "它", "他", "她"):
                return term
    return None


def wants_summary(question: str) -> bool:
    q = question[-600:]
    return bool(_SUMMARY.search(q) and _WHOLE.search(q))


# ------------------------------------------------------------------------------------------------ planning
@dataclass
class Plan:
    """A rebuilt request: ``messages`` to render, message prefixes worth snapshotting, extra tools, and info."""
    messages: list[dict]
    checkpoint_msgs: list[int]
    info: dict
    conv: Conversation | None = None
    tools: list[dict] = field(default_factory=list)
    lang: str = "en"

    def run_tool(self, name: str, args: dict) -> str | None:
        """Run ``context_search`` / ``context_read``; ``None`` for any other tool."""
        conv = self.conv
        if conv is None or name not in CONTEXT_TOOL_NAMES:
            return None
        t = TEXTS[self.lang]
        with conv.lock:
            if name == "context_search":
                q = str(args.get("query", "")).strip()
                try:
                    lim = max(1, min(20, int(args.get("limit") or 8)))
                except (TypeError, ValueError):
                    lim = 8
                hits = conv.search(q, lim) if q else []
                if not hits:
                    return "(no matches)"
                rows = []
                for ch, _strength in hits:
                    body = re.sub(r"\s+", " ", conv.chunk_text(ch)).strip()
                    role = t.get(conv.msgs[ch.pos].role, conv.msgs[ch.pos].role)
                    rows.append(f"[chunk {ch.cid}] #{ch.pos} {role}: {body[:400]}{'…' if len(body) > 400 else ''}")
                return "\n\n".join(rows)
            try:
                cid = int(args.get("chunk"))
                cnt = max(1, min(4, int(args.get("count") or 1)))
            except (TypeError, ValueError):
                return "(chunk must be an integer id from context_search)"
            rows = []
            for c in range(cid, cid + cnt):
                ch = conv.chunk(c)
                if ch is None:
                    break
                rows.append(f"[chunk {ch.cid}] #{ch.pos} {t.get(conv.msgs[ch.pos].role, '')}:\n{conv.chunk_text(ch)}")
            return "\n\n".join(rows) if rows else "(no such chunk)"


class LongContext:
    """Server-side long-context manager: decides when a request needs it and builds the windowed prompt.

    ``render(messages, tools, add_generation_prompt=True)`` renders with the request's chat-template options;
    the server passes a fresh one per request (thinking on/off changes the system prompt)."""

    def __init__(self, tokenizer, *, n_ctx: int, window: int = 0, recall: int = 4096, reserve: int = 4096,
                 capacity: int = 10_000_000, root: str | None = None, max_open: int = 8, chunk_tokens: int = 512,
                 log=None):
        self.tok = tokenizer
        self.n_ctx, self.recall_budget, self.reserve, self.capacity = n_ctx, recall, reserve, capacity
        self.window = min(window or n_ctx, n_ctx) - reserve
        self.root, self.max_open, self.chunk_tokens, self.log = root, max_open, chunk_tokens, log
        if root:
            os.makedirs(root, exist_ok=True)
        self.convs: OrderedDict[str, Conversation] = OrderedDict()
        self.lock = threading.Lock()
        self.last: dict = {}

    # -------------------------------------------------------------------------------------------- tokens
    def count(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        return [len(e.ids) for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def n_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    # -------------------------------------------------------------------------------------------- store
    def conversation(self, key: str) -> Conversation:
        with self.lock:
            conv = self.convs.get(key)
            if conv is None:
                path = os.path.join(self.root, key + ".sqlite") if self.root else None
                conv = self.convs[key] = Conversation(path, self.count, self.chunk_tokens)
                while len(self.convs) > self.max_open:
                    _, old = self.convs.popitem(last=False)
                    with old.lock:
                        old.con.close()
            self.convs.move_to_end(key)
            return conv

    @staticmethod
    def key_of(messages: Sequence[dict], conv_id: str | None) -> str:
        """Which archive a request belongs to: the client's conversation id, else its first two messages after
        the system prompt (the system prompt is left out: many clients rewrite it every turn)."""
        if conv_id:
            return "id-" + hashlib.sha1(str(conv_id).encode()).hexdigest()[:24]
        b = 1 if messages and messages[0].get("role") == "system" else 0
        head = [[m.get("role"), m.get("content") or ""] for m in messages[b:b + 2]]
        return "h-" + hashlib.sha1(json.dumps(head, ensure_ascii=False).encode()).hexdigest()[:24]

    # -------------------------------------------------------------------------------------------- decide
    def fits(self, messages: Sequence[dict], tools, render) -> bool:
        limit = self.n_ctx - self.reserve
        chars = sum(len(m.get("content") or "") + len(m.get("reasoning_content") or "") for m in messages)
        chars += len(json.dumps(tools, ensure_ascii=False)) if tools else 0
        if chars + 8 * len(messages) < limit // 2:             # >2 tokens per character never happens in bulk
            return True
        if chars > 4 * limit:
            return False
        return self.n_tokens(render(list(messages), tools)) <= limit

    def prepare(self, messages: list[dict], tools, render, conv_id: str | None = None,
                agent: bool = False) -> Plan | None:
        """``None`` when the request fits the context as it is; otherwise the windowed :class:`Plan`."""
        if not messages or self.fits(messages, tools, render):
            return None
        t0 = time.perf_counter()
        base = 1 if messages[0].get("role") == "system" and len(messages) > 1 else 0
        conv = self.conversation(self.key_of(messages, conv_id))
        all_tools = list(tools or []) + (CONTEXT_TOOLS if agent else [])
        with conv.lock:
            toks = [0] * base + conv.sync(messages, base)
            t_sync = time.perf_counter() - t0
            total = sum(toks)
            if total > self.capacity:
                from ..qwen35.server import RequestError
                raise RequestError(400, f"conversation ({total} tokens) exceeds the long-context capacity "
                                        f"({self.capacity})", "exceed_context_size_error",
                                   n_prompt_tokens=total, n_ctx=self.capacity)
            extra = max(0, self._overhead(render) - 6)        # the stored counts assume 6 tokens of markup
            plan_toks = [t + extra if i >= base else t for i, t in enumerate(toks)]
            slack = 0
            for _ in range(4):                                 # estimates are per message; check the real prompt
                plan = self._plan(conv, messages, plan_toks, base, tools, render, agent, slack)
                n_prompt = self.n_tokens(render(plan.messages, all_tools or None))
                if n_prompt <= self.window:
                    break
                slack += n_prompt - self.window + 128
        plan.info.update({"total_tokens": total, "prompt_tokens": n_prompt, "index_ms": round(t_sync * 1000, 1),
                          "plan_ms": round((time.perf_counter() - t0 - t_sync) * 1000, 1), "chunks": conv.n_chunks})
        self.last = plan.info
        if self.log:
            self.log(f"[longctx] {total} tokens / {len(messages)} msgs -> window from #{plan.info['window_start']}, "
                     f"recalled {len(plan.info['recalled'])} chunks, index {plan.info['index_ms']} ms, "
                     f"plan {plan.info['plan_ms']} ms")
        return plan

    def _overhead(self, render) -> int:
        """Tokens of role markup per message under this chat template (measured once)."""
        if getattr(self, "_markup", None) is None:
            probe = [{"role": "system", "content": "s"}]
            a = self.n_tokens(render(probe, None, add_generation_prompt=False))
            b = self.n_tokens(render(probe + [{"role": "user", "content": "x"},
                                              {"role": "assistant", "content": "y"}], None,
                                     add_generation_prompt=False))
            self._markup = max(1, (b - a - 2 + 1) // 2)
        return self._markup

    def _plan(self, conv: Conversation, messages: list[dict], toks: list[int], base: int, tools, render,
              agent: bool, slack: int = 0) -> Plan:
        n = len(messages)
        u = max((i for i in range(base, n) if messages[i].get("role") == "user"), default=n - 1)
        lang = detect_lang(" ".join((messages[i].get("content") or "")[:2000] for i in range(min(n, base + 1))))
        T = TEXTS[lang]
        all_tools = list(tools or []) + (CONTEXT_TOOLS if agent else [])
        if base:
            sys_tok = self.n_tokens(render(messages[:base], all_tools or None, add_generation_prompt=False))
        else:
            sys_tok = 32 + (len(json.dumps(all_tools, ensure_ascii=False)) // 2 if all_tools else 0)
        budget = max(1024, self.window - sys_tok - 192 - self.recall_budget - slack)
        cap = max(1024, budget // 3)                           # longer messages in the window are elided
        caps = [cap] * n
        eff = [min(t, cap) for t in toks]
        if sum(eff[u:]) > budget:                              # the current turn alone is too long
            per = max(256, budget // max(1, n - u))
            for i in range(u, n):
                caps[i], eff[i] = per, min(toks[i], per)
            s = u
        else:
            suffix = [0] * (n + 1)
            for i in range(n - 1, -1, -1):
                suffix[i] = suffix[i + 1] + eff[i]
            s_star = next(i for i in range(base, u + 1) if suffix[i] <= budget)
            step = max(256, budget // 2)
            s, c, prev = s_star, 0, -1
            for i in range(base, u + 1):                       # the first block boundary at or after s_star
                blk = c // step
                if i >= s_star and (i == base or blk != prev):
                    s = i
                    break
                prev = blk
                c += eff[i]
        archived_tokens = sum(toks[base:s])
        planned: list[dict] = list(messages[:base])
        checkpoints = [base] if base else []
        if s > base:
            planned.append({"role": "system", "content": T["note"].format(msgs=s - base,
                                                                         tokens=_fmt_tokens(archived_tokens))})
        shown: dict[int, set[int]] = {}
        elided, recall_at = 0, len(planned)
        for i in range(s, n):
            m = messages[i]
            if toks[i] > caps[i] and i in conv.msgs:
                m, shown[i] = self._elide(conv, i, m, caps[i], T)
                elided += 1
            if i == u:                                 # before the last user message too: edits/regenerations
                checkpoints.append(len(planned))
            planned.append(m)
            if i == u:
                recall_at = len(planned)
                checkpoints.append(recall_at)

        def visible(ch: Chunk) -> bool:
            if ch.pos < s:
                return False
            parts = shown.get(ch.pos)
            return parts is None or ch.part in parts

        query = message_text(messages[u])[-2000:] if u >= base else ""
        prev_reply = next((messages[i] for i in range(u - 1, base - 1, -1) if messages[i].get("role") == "assistant"),
                          None)
        context = message_text(prev_reply)[-1000:] if prev_reply else ""
        key = (u, conv.msgs[u].hash if u in conv.msgs else "", s, tuple(sorted(shown)))
        cached = conv.recall_cache.get(key)
        if cached is None:
            cached = self._recall_block(conv, messages, s, base, u, query, context, visible, T)
            conv.recall_cache[key] = cached
            while len(conv.recall_cache) > 16:
                conv.recall_cache.popitem(last=False)
        note, info = cached
        if note and u >= base:
            planned.insert(recall_at, {"role": "system", "content": note})
        info = dict(info, window_start=s, archived_messages=s - base, archived_tokens=archived_tokens,
                    elided_messages=elided, lang=lang, window_budget=self.window)
        return Plan(planned, checkpoints, info, conv, CONTEXT_TOOLS if agent else [], lang)

    @staticmethod
    def _elide(conv: Conversation, pos: int, m: dict, cap: int, T: dict) -> tuple[dict, set[int]]:
        """Keep about ``cap`` tokens of an over-long message - its head and tail chunks - and mark the gap.
        Returns the shortened message and the chunk parts it still shows."""
        chunks = conv.chunks.get(pos, [])
        content = m.get("content") or ""
        m = dict(m)
        if m.get("reasoning_content"):
            m["reasoning_content"] = ""                        # an over-long message keeps no old reasoning
        info = conv.msgs[pos]
        if len(chunks) >= 3:
            head, tail, used = [], [], 0
            lo, hi = 0, len(chunks) - 1
            while lo <= hi and (not head or used + chunks[lo].tokens <= cap // 2):
                head.append(chunks[lo])
                used += chunks[lo].tokens
                lo += 1
            used = 0
            while hi >= lo and (not tail or used + chunks[hi].tokens <= cap // 2):
                tail.insert(0, chunks[hi])
                used += chunks[hi].tokens
                hi -= 1
            a, b = min(head[-1].end, len(content)), min(tail[0].start, len(content)) if tail else len(content)
            hidden = sum(c.tokens for c in chunks[lo:hi + 1])
            if tail and b > a and hidden:
                m["content"] = content[:a] + T["elided"].format(tokens=_fmt_tokens(hidden)) + content[b:]
                return m, {c.part for c in head + tail}
        keep = max(64, int(len(content) * cap / max(info.tokens, 1)))
        if len(content) > keep:
            h = keep // 2
            hidden = max(0, info.tokens - cap)
            m["content"] = content[:h] + T["elided"].format(tokens=_fmt_tokens(hidden)) + content[len(content) - (keep - h):]
            a, b = h, len(content) - (keep - h)
            return m, {c.part for c in chunks if c.end <= a or c.start >= b}
        return m, {c.part for c in chunks}

    def _recall_block(self, conv, messages, s, base, u, query, context, visible, T) -> tuple[str, dict]:
        lines, info = [], {"recalled": [], "global": None}
        budget = self.recall_budget
        term = count_term(query)
        if term:
            low = term.lower()
            per = {"user": 0, "assistant": 0, "other": 0}
            first = last = None
            for i, m in enumerate(messages):
                if i == u:                                     # the question itself does not count
                    continue
                txt = message_text(m)
                k = txt.lower().count(low) if term.isascii() else txt.count(term)
                if k:
                    role = m.get("role") if m.get("role") in ("user", "assistant") else "other"
                    per[role] += k
                    first = i if first is None else first
                    last = i
            total = sum(per.values())
            where = T["where"].format(first=first, last=last) if total else ""
            lines.append(T["count"].format(msgs=len(messages) - 1, term=term, n=total, nu=per["user"],
                                           na=per["assistant"], no=per["other"], where=where))
            info["global"] = {"kind": "count", "term": term, "count": total}
            budget -= 160
        if wants_summary(query) and s > base:
            arch = [c for p in range(base, s) for c in conv.chunks.get(p, [])]
            if arch:
                per_ex = 160
                nb = max(1, min(len(arch), budget // (per_ex + 12)))
                picks = [arch[int((j + 0.5) * len(arch) / nb)] for j in range(nb)]
                lines.append(T["summary"].format(msgs=s - base))
                for ch in picks:
                    body = conv.chunk_text(ch)
                    ratio = len(body) / max(ch.tokens, 1)
                    body = re.sub(r"\s+", " ", body).strip()[:int(per_ex * ratio)]
                    lines.append(f"#{ch.pos} {T.get(conv.msgs[ch.pos].role, '')}: {body}…")
                info["global"] = {"kind": "summary", "excerpts": len(picks)}
                return "\n".join(lines), info
        hits = conv.recall(query, context, budget, visible)
        if hits:
            lines.append(T["recall"])
            last_pos = None
            for ch in hits:
                role = T.get(conv.msgs[ch.pos].role, conv.msgs[ch.pos].role)
                label = f"#{ch.pos} {role}" if ch.pos != last_pos else f"#{ch.pos} (…)"
                lines.append(f"{label}: {conv.chunk_text(ch).strip()}")
                last_pos = ch.pos
                info["recalled"].append({"msg": ch.pos, "chunk": ch.cid, "tokens": ch.tokens})
        return ("\n".join(lines), info) if lines else ("", info)

    def status(self) -> dict:
        return {"enabled": True, "window": self.window, "recall": self.recall_budget, "capacity": self.capacity,
                "conversations": len(self.convs), "last": self.last}
