"""Millions of tokens of context on top of the native Qwen3.5 runtime.

Same shape as DeepInfer's long-context path (see ``deepinfer/longctx_suite.py``):
the document is chunked and indexed in SQLite FTS5, a question retrieves the
best chunks, and only that short evidence window is encoded into the model's KV
cache.  Nothing tries to materialise a 10M-token KV cache - at 16 bytes/token/head
that would be terabytes - so "10M context" here means: the whole document is
indexed, searchable and answerable, and every answer is grounded in the retrieved
lines.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    seq INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
"""

_WORD = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


@dataclass
class Hit:
    text: str
    source: str
    seq: int
    score: float

    def as_dict(self) -> dict:
        return {"source": self.source, "seq": self.seq, "score": round(self.score, 4),
                "chars": len(self.text)}


@dataclass
class LongContext:
    """Chunked, indexed, retrievable context."""

    path: Path
    chunk_chars: int = 1800
    overlap: int = 200
    conn: sqlite3.Connection | None = None
    sources: dict[str, int] = field(default_factory=dict)
    chars_indexed: int = 0
    index_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self._restore_stats()

    def _restore_stats(self) -> None:
        cur = self.conn.execute("SELECT source, COUNT(*) FROM chunks GROUP BY source")
        for source, count in cur.fetchall():
            self.sources[source] = int(count)
        row = self.conn.execute("SELECT COALESCE(SUM(LENGTH(text)), 0) FROM chunks").fetchone()
        self.chars_indexed = int(row[0] or 0)

    # ------------------------------------------------------------------ write
    def add(self, text: str, name: str = "text") -> int:
        """Index ``text`` under ``name``; returns the number of chunks added."""
        start = time.time()
        rows = []
        step = max(1, self.chunk_chars - self.overlap)
        for seq, offset in enumerate(range(0, max(1, len(text)), step)):
            piece = text[offset:offset + self.chunk_chars]
            if not piece.strip():
                continue
            rows.append((name, seq, piece))
        if not rows:
            return 0
        self.conn.executemany("INSERT INTO chunks(source, seq, text) VALUES (?,?,?)", rows)
        self.conn.commit()
        self.sources[name] = self.sources.get(name, 0) + len(rows)
        self.chars_indexed += sum(len(r[2]) for r in rows)
        self.index_seconds += time.time() - start
        return len(rows)

    def reset(self) -> None:
        self.conn.executescript("DELETE FROM chunks; DELETE FROM chunks_fts;")
        self.conn.commit()
        self.sources.clear()
        self.chars_indexed = 0

    # ------------------------------------------------------------------- read
    def search(self, query: str, top_k: int = 6) -> list[Hit]:
        terms = _WORD.findall(query)
        # FTS5 trigram needs >= 3 chars per term; keep CJK runs and long words
        terms = [t for t in terms if len(t) >= 3] or [query.strip()[:64]] if query.strip() else []
        hits: list[Hit] = []
        if terms:
            match = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms[:12])
            try:
                cur = self.conn.execute(
                    "SELECT c.text, c.source, c.seq, bm25(chunks_fts) AS score "
                    "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                    "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?", (match, top_k))
                hits = [Hit(text=r[0], source=r[1], seq=int(r[2]), score=-float(r[3])) for r in cur.fetchall()]
            except sqlite3.OperationalError:
                hits = []
        if not hits:  # very short query: fall back to LIKE
            needle = query.strip()[:64]
            if needle:
                cur = self.conn.execute(
                    "SELECT text, source, seq FROM chunks WHERE text LIKE ? LIMIT ?",
                    (f"%{needle}%", top_k))
                hits = [Hit(text=r[0], source=r[1], seq=int(r[2]), score=0.0) for r in cur.fetchall()]
        return hits

    def status(self) -> dict:
        return {
            "chunks": sum(self.sources.values()),
            "sources": dict(self.sources),
            "chars": self.chars_indexed,
            "index_seconds": round(self.index_seconds, 3),
            "db_bytes": self.path.stat().st_size if self.path.exists() else 0,
        }

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None


def build_prompt(question: str, hits: Sequence[Hit], *, max_chars: int = 6000) -> list[dict]:
    """Turn retrieved chunks into a chat message list for the generator."""
    evidence: list[str] = []
    used = 0
    for hit in hits:
        block = f"[{hit.source} #{hit.seq}]\n{hit.text}"
        if used + len(block) > max_chars:
            break
        evidence.append(block)
        used += len(block)
    context = "\n\n".join(evidence) if evidence else "(no matching passage found)"
    return [
        {"role": "system",
         "content": "你是资料检索助手。只依据给出的片段回答，引用不到就直说不知道。"},
        {"role": "user",
         "content": f"资料片段：\n{context}\n\n问题：{question}"},
    ]
