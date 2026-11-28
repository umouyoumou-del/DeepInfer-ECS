"""Oracle for deepinfer/longctx_suite.py (P12): exec the original source, dump every observable result.

The module itself only needs the standard library; its one project import, ``final_answer`` from
``deepinfer/moe/latent_reread.py``, lives in a torch module.  That function is extracted from the real
source with ``ast`` and exec'd on its own (it is pure string code), then installed as the stub module
``deepinfer.moe.latent_reread`` before longctx_suite.py is exec'd -- both results come from the original
lines, nothing is re-typed here.

The tokenizer is injected (production passes a HF tokenizer): ``ByteTok`` below is a deterministic byte-level
stand-in with GPT-2's bytes_to_unicode pieces (so "\\n" is "Ċ") and a few greedy merges (so a piece can *end*
with "Ċ" without being it).  ``aether/test_longctx_suite.ae`` implements the same stand-in.

Run:  python3 -I aether/oracle_longctx_suite.py   ->  aether/expected_longctx_suite.json
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import types
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SUITE = REPO / "deepinfer" / "longctx_suite.py"
REREAD = REPO / "deepinfer" / "moe" / "latent_reread.py"


# ------------------------------------------------------------------ load the original code
def load_final_answer():
    tree = ast.parse(REREAD.read_text(encoding="utf-8"), filename=str(REREAD))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "final_answer")
    ns: dict = {"__name__": "deepinfer.moe.latent_reread"}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(REREAD), "exec"), ns)
    return ns["final_answer"]


def load_suite():
    for name in ("deepinfer", "deepinfer.moe"):
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
    reread = types.ModuleType("deepinfer.moe.latent_reread")
    reread.final_answer = load_final_answer()
    sys.modules["deepinfer.moe.latent_reread"] = reread
    mod = types.ModuleType("deepinfer.longctx_suite")
    mod.__file__ = str(SUITE)
    sys.modules["deepinfer.longctx_suite"] = mod
    exec(compile(SUITE.read_text(encoding="utf-8"), str(SUITE), "exec"), mod.__dict__)
    return mod


# ------------------------------------------------------------------ tokenizer stand-in
def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


MERGES = [(b"    ", 257), (b"e\n", 258), (b"de", 259), (b")\n", 260)]   # longest first


class ByteTok:
    bos_token_id = 256

    def __init__(self) -> None:
        self.b2u = bytes_to_unicode()
        self.piece = {i: self.b2u[i] for i in range(256)}
        self.piece[256] = "<|bos|>"
        for seq, tid in MERGES:
            self.piece[tid] = "".join(self.b2u[b] for b in seq)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        data = text.encode("utf-8")
        out, i = [], 0
        while i < len(data):
            for seq, tid in MERGES:
                if data.startswith(seq, i):
                    out.append(tid)
                    i += len(seq)
                    break
            else:
                out.append(data[i])
                i += 1
        return out

    def convert_ids_to_tokens(self, ids):
        return [self.piece[i] for i in ids]


# ------------------------------------------------------------------ canonical encoding
def enc(v) -> str:
    if v is None:
        return "None"
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "f:" + struct.pack("<d", v).hex()
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(enc(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(repr(k) + ": " + enc(x) for k, x in v.items()) + "}"
    raise TypeError(type(v))


def ids_digest(ids: list[int]) -> dict:
    return {"n": len(ids), "sha": hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest(),
            "head": ids[:12], "tail": ids[-12:]}


# ------------------------------------------------------------------ fixture tree
class Fixtures:
    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="oracle-longctx-"))
        self.entries: list[dict] = []

    def dir(self, rel: str) -> None:
        (self.root / rel).mkdir(parents=True, exist_ok=True)
        self.entries.append({"kind": "dir", "path": rel})

    def bin(self, rel: str, data: bytes) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        self.entries.append({"kind": "bin", "path": rel, "b64": base64.b64encode(data).decode()})

    def link(self, target: str, rel: str) -> None:
        os.symlink(target, self.root / rel)
        self.entries.append({"kind": "link", "path": rel, "target": target})

    def scrub(self, s: str) -> str:
        return s.replace(str(self.root), "{ROOT}")


def build_tree(fx: Fixtures) -> None:
    fx.bin("lib/a.py", b"import os\n\ndef f():\n    return 1\n\n\nclass Node:\n    pass\n")
    fx.bin("lib/b.py", b"x = 1\r\ny = 2\r\nz = (x\r\n     + y)\r\n")
    fx.bin("lib/c.txt", b"not python\n")
    fx.bin("lib/.hidden.py", b"secret = 1\n")
    fx.bin("lib/bad.py", b"s = '\xff\xfe'\nt = 2\n\xe4\xbd\n")
    fx.bin("lib/bom.py", b"\xef\xbb\xbfprint('bom')\n")
    fx.bin("lib/cjk.py", "# 中文注释\nname = '数据'\nvalue = 'ｆｕｌｌ'\n".encode("utf-8"))
    fx.bin("lib/pkg/__init__.py", b"")
    fx.bin("lib/pkg/mod.py", b"def de(a, b):\n    return (a\n            + b)\n\nVALUE = de(1, 2)\n" * 3)
    fx.bin("lib/pkg/.hid/z.py", b"hidden = True\n")
    fx.bin("lib/site-packages/s.py", b"vendored = 1\n")
    fx.bin("lib/pkg/my-site-packages/q.py", b"also_vendored = 1\n")
    fx.bin("lib/x.py/inner.py", b"inner = 'x'\n")
    fx.link("pkg", "lib/link")
    fx.bin("lib/zz.py", b"last = True\n")
    fx.dir("empty_root")
    fx.bin("empty_root/readme.txt", b"no python here\n")
    fx.dir("dirs_only/x.py")


# ------------------------------------------------------------------ cases
SEEDS = [0, 1, 7, 42, 1234, 20261127, -3, 2**31 - 1, 2**40]

ANSWERS = [
    "Answer: 1234567", "answer: 1234567, 7654321", "The number is 1234567.", "", "Answer:", "Answer:   ",
    "ANSWER: 1111111", "Answer: 1234567\nAnswer: 2222222", "answer:answer: 3333333",
    "Answer: x1234567y", "Answer: 12345678", "Answer: 123456", "Answer: 1234567_8", "Answer: ١٢٣٤٥٦٧",
    "Answer: １２３４５６７", "Answer: 1234567１", "İİAnswer: 4444444 tail", "İ answer: 5555555",
    "\x1c Answer: 6666666 \x1f", "　Answer:　7777777　", "Answer: ABCDE, FGHIJ", "Answer: ABCDEF",
    "Answer: 答案ABCDE", "Answer: ABCDE答案", "Answer: _ABCDE", "Answer: ABCDE_", "Answer: aABCDE", "Answer: ²ABCDE",
    "Answer: (ABCDE) [FGHIJ] KLMNO.", "Answer: abcde ABCDE", "Answer: ÀBCDE ABCDÉ", "Answer: ABCDÉ",
    "Answer: QWERT, ASDFG, ZXCVB, POIUY, LKJHG, MNBVC", "Σ ANSWER: 8888888", "answer: 9999999 and 1234567 and 9999999",
]


def suite_cases(m) -> list[dict]:
    out = []
    for seed in SEEDS:
        needles, questions = m.build_suite(seed)
        out.append({"seed": seed, "needles": enc(needles), "questions": enc(questions),
                    "n_needles": len(needles), "n_questions": len(questions)})
    return out


def one_pass_length(root: str, tok: ByteTok) -> int:
    """Tokens in one pass over the haystack -- only used to *choose* boundary counts (total - 1, total, ...);
    every expected value below comes from the original haystack_tokens itself."""
    import glob as _glob
    total = 0
    for path in sorted(_glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        if "site-packages" in path:
            continue
        try:
            text = Path(path).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        total += len(tok.encode(f"\n# {os.path.relpath(path, root)}\n{text}", add_special_tokens=False))
    return total


def haystack_cases(m, fx: Fixtures, tok: ByteTok) -> list[dict]:
    root = str(fx.root / "lib")
    out = []
    total = one_pass_length(root, tok)
    counts = [0, 1, 17, 300, total - 1, total, total + 1, 2 * total + 5, -4]
    for root_form in (root, root + "/"):
        for count in counts:
            try:
                ids = m.haystack_tokens(tok, root_form, count)
                out.append({"root": fx.scrub(root_form), "count": count, "result": ids_digest(ids)})
            except Exception as e:  # noqa: BLE001 - recorded, compared as text
                out.append({"root": fx.scrub(root_form), "count": count, "error": f"{type(e).__name__}:{fx.scrub(str(e))}"})
    for bad in ("empty_root", "dirs_only", "missing_root"):
        try:
            ids = m.haystack_tokens(tok, str(fx.root / bad), 10)
            out.append({"root": "{ROOT}/" + bad, "count": 10, "result": ids_digest(ids)})
        except Exception as e:  # noqa: BLE001
            out.append({"root": "{ROOT}/" + bad, "count": 10, "error": f"{type(e).__name__}:{fx.scrub(str(e))}"})
    return [{"period": total}] + out


def line_start_cases(m, tok: ByteTok) -> list[dict]:
    text = "ab\ncde\n\nfghij e\nk)\nlmnop" * 3
    pieces = tok.convert_ids_to_tokens(tok.encode(text, add_special_tokens=False))
    out = []
    for depth in (0.0, 0.02, 0.1, 0.5, 0.731, 0.98, 1.0, 1.7):
        for length in (len(pieces), len(pieces) - 5, 10, 1, 0, -7):
            out.append({"depth": "f:" + struct.pack("<d", depth).hex(), "dval": depth, "length": length,
                        "cut": m.line_start(pieces, depth, length)})
    long_pieces = ["a"] * 5000 + ["Ċ"]
    # depth 0.001 -> cut 5, then the scan for a line start is capped at cut + 4096 (the only "Ċ" is at 5000)
    for depth in (0.001, 0.0001, 0.2):
        out.append({"depth": "f:" + struct.pack("<d", depth).hex(), "dval": depth, "length": 5001, "long": True,
                    "cut": m.line_start(long_pieces, depth, 5001)})
    return out


def document_cases(m, fx: Fixtures, tok: ByteTok) -> list[dict]:
    root = str(fx.root / "lib")
    out = []
    for seed, target in ((1234, 3000), (1234, 12000), (7, 5000), (42, 1500), (0, -1)):
        needles, _ = m.build_suite(seed)
        if target < 0:      # body_length exactly 0
            header = m.header_ids(tok)
            target = len(header) + sum(len(tok.encode(f"\n{n['text']}\n", add_special_tokens=False)) for n in needles)
        doc = m.build_document(tok, target, needles, root)
        out.append({"seed": seed, "target": target, "doc": ids_digest(doc), "hash": m.document_hash(doc),
                    "needles": enc([{k: n[k] for k in ("group", "depth", "position", "length")} for n in needles])})
    return out


def score_cases(m) -> list[dict]:
    _, questions = m.build_suite(1234)
    by_kind: dict[str, dict] = {}
    for q in questions:
        by_kind.setdefault(q["kind"], q)
    vt = by_kind["VT"]
    out = []
    picks = [by_kind["MK"], by_kind["MV"], by_kind["MQ"], vt, by_kind["2H"]]
    extra_answers = [
        "Answer: " + ", ".join(vt["expected"]),
        "Answer: " + ", ".join(vt["expected"] + vt["forbidden"][:1]),
        "Answer: " + ", ".join(vt["expected"][:-1]),
        "answer: " + " ".join(by_kind["MV"]["expected"]),
        "Answer: " + "\n".join(f"key: {v}" for v in by_kind["MQ"]["expected"]),
        "Answer: " + by_kind["MK"]["expected"][0] + " " + by_kind["MK"]["expected"][0],
        "Answer: " + by_kind["2H"]["expected"][0] + ", 1000000",
        "Answer: " + by_kind["MK"]["expected"][0] + ", 7654321",     # exact=True with a complete hit plus an extra
    ]
    for qi, q in enumerate(picks):
        for ai, a in enumerate(ANSWERS + extra_answers):
            out.append({"q": qi, "a": ai, "score": enc(m.score(q, a))})
    return [{"questions": enc(picks), "answers": ANSWERS + extra_answers}] + out


def final_answer_cases(m) -> list[dict]:
    fa = sys.modules["deepinfer.moe.latent_reread"].final_answer
    return [{"text": t, "out": fa(t)} for t in ANSWERS]


def main() -> None:
    m = load_suite()
    tok = ByteTok()
    fx = Fixtures()
    try:
        build_tree(fx)
        data = {
            "meta": {"source_sha256": hashlib.sha256(SUITE.read_bytes()).hexdigest(),
                     "reread_sha256": hashlib.sha256(REREAD.read_bytes()).hexdigest(),
                     "python": sys.version.split()[0]},
            "fixtures": fx.entries,
            "constants": {"MK_KEYS": m.MK_KEYS, "MV_KEY": m.MV_KEY, "MV_NEAR": m.MV_NEAR, "MQ_KEYS": m.MQ_KEYS,
                          "QUOTE_FIRST": m.QUOTE_FIRST, "CODE_ONLY": m.CODE_ONLY, "NEUTRAL_PROMPT": m.NEUTRAL_PROMPT,
                          "TWO_HOP": enc(m.TWO_HOP)},
            "header": m.header_ids(tok),
            "hash_cases": [{"ids": ids, "hash": m.document_hash(ids)} for ids in ([], [0], [1, 22, 333], list(range(300)))],
            "suite": suite_cases(m),
            "haystack": haystack_cases(m, fx, tok),
            "line_start": line_start_cases(m, tok),
            "documents": document_cases(m, fx, tok),
            "score": score_cases(m),
            "final_answer": final_answer_cases(m),
        }
    finally:
        shutil.rmtree(fx.root, ignore_errors=True)
    out = HERE / "expected_longctx_suite.json"
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out.relative_to(REPO)}  ({len(text.encode())} bytes, sha256 "
          f"{hashlib.sha256(text.encode()).hexdigest()[:16]})  suite={len(data['suite'])} "
          f"haystack={len(data['haystack']) - 1} line_start={len(data['line_start'])} "
          f"documents={len(data['documents'])} score={len(data['score']) - 1}")


if __name__ == "__main__":
    main()
