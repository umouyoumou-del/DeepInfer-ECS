"""moe/span_index.py 的对照基准（纯标准库 + torch 桩）。

``span_index.py`` 顶部 ``import torch`` 只为类型注解（dataclass 字段里没有张量），
因此注入一个极简 torch 桩后即可整份 exec 原版源码，得到逐字节可信的基准。

采集的场景（Aether 侧必须逐条复刻）：

  add_document
    * 整除 / 有余数 / span_size=1 / span_size>len / 空文档
    * 多文档连续 span_id
    * span_size<=0 → ``ValueError: span_size must be positive``
  search
    * 基本重叠排序
    * 同分按 span_id 升序（关键：``sort(key=lambda it: (-it[0], it[1]))``）
    * 长度归一（长 span 不因命中多而占优）
    * top_k 截断 / top_k<=0 → []
    * 空 query → []
    * query 完全无命中 → []
    * score>0 过滤（0 分不进结果）
    * 返回结构 ``[(span_id, score), ...]``
  assemble_context
    * sink/retrieved/recent 顺序、positions=range、provenance 三态
  assemble_from_index
    * 返回 (context, ranked)，context 由 ranked 的 span 拼出
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _install_torch_stub() -> None:
    """span_index 只用 torch 做注解，给三个 dtype 即可（与 model_spec 桩同款）。"""

    class _Dtype:
        def __init__(self, name: str):
            self.name = name

        def __str__(self) -> str:
            return "torch." + self.name

        def __repr__(self) -> str:
            return "torch." + self.name

    torch = types.ModuleType("torch")
    torch.bfloat16 = _Dtype("bfloat16")
    torch.float16 = _Dtype("float16")
    torch.float32 = _Dtype("float32")
    sys.modules["torch"] = torch


_install_torch_stub()

_SRC = ROOT / "deepinfer" / "moe" / "span_index.py"
_mod = types.ModuleType("deepinfer.moe.span_index")
_mod.__file__ = str(_SRC)
# 必须注册进 sys.modules：源码用了 ``from __future__ import annotations``，
# dataclass 解析注解时要回头查 ``sys.modules[cls.__module__]``。
sys.modules["deepinfer.moe.span_index"] = _mod
exec(compile(_SRC.read_text(encoding="utf-8"), str(_SRC), "exec"), _mod.__dict__)

SpanIndex = _mod.SpanIndex
Span = _mod.Span
assemble_context = _mod.assemble_context
assemble_from_index = _mod.assemble_from_index


def enc_ranked(ranked) -> list:
    """[(span_id, score)] → [[span_id, str(score)]]。用 str(score) 绕开浮点格式化差异。"""
    out = []
    for span_id, score in ranked:
        out.append([int(span_id), str(score)])
    return out


def enc_context(ctx) -> dict:
    prov = []
    for kind, idx in ctx.provenance:
        prov.append(f"{kind}:{int(idx)}")
    return {
        "token_ids": [int(t) for t in ctx.token_ids],
        "positions": [int(p) for p in ctx.positions],
        "provenance": prov,
        "len": len(ctx),
    }


def build_two_docs() -> object:
    """文档 A 整除+余数；文档 B 短 span，用于同分与归一化。"""
    idx = SpanIndex()
    ida = idx.add_document([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], span_size=4)
    idb = idx.add_document([1, 1, 2, 2, 3], span_size=2)
    return idx, ida, idb


def main() -> None:
    data: dict = {}

    # ---------------------------------------------------------- add_document
    idx = SpanIndex()
    added = idx.add_document([10, 20, 30, 40, 50, 60, 70, 80, 90], span_size=4)
    data["add_exact"] = {
        "added": list(added),
        "num_spans": len(idx.spans),
        "spans": [
            {"span_id": s.span_id, "token_ids": list(s.token_ids), "start": s.start, "length": s.length}
            for s in idx.spans
        ],
    }

    idx2 = SpanIndex()
    added2 = idx2.add_document([1, 2, 3], span_size=2)
    data["add_remainder"] = {
        "added": list(added2),
        "spans": [
            {"span_id": s.span_id, "token_ids": list(s.token_ids), "start": s.start, "length": s.length}
            for s in idx2.spans
        ],
    }

    idx3 = SpanIndex()
    added3 = idx3.add_document([7, 8], span_size=10)
    data["add_oversize"] = {"added": list(added3), "num_spans": len(idx3.spans)}

    idx4 = SpanIndex()
    added4 = idx4.add_document([], span_size=4)
    data["add_empty"] = {"added": list(added4), "num_spans": len(idx4.spans)}

    idx5 = SpanIndex()
    added5 = idx5.add_document([5, 6, 7], span_size=1)
    data["add_one"] = {"added": list(added5), "num_spans": len(idx5.spans)}

    # span_size <= 0
    idx6 = SpanIndex()
    try:
        idx6.add_document([1, 2], span_size=0)
        data["add_zero_span_size"] = "<no error raised>"
    except Exception as exc:  # noqa: BLE001
        data["add_zero_span_size"] = f"{type(exc).__name__}: {exc}"

    idx7 = SpanIndex()
    try:
        idx7.add_document([1, 2], span_size=-3)
        data["add_neg_span_size"] = "<no error raised>"
    except Exception as exc:  # noqa: BLE001
        data["add_neg_span_size"] = f"{type(exc).__name__}: {exc}"

    # ---------------------------------------------------------- search
    idxs, ida, idb = build_two_docs()
    data["two_docs"] = {"ida": list(ida), "idb": list(idb)}
    # 内部状态快照：锁住 _lengths 与 _postings 的确切内容（二者虽是只写字段，
    # 但仍应逐字复刻 Python，防止实现漂移）。
    data["internal_lengths"] = {str(k): int(v) for k, v in idxs._lengths.items()}
    data["internal_postings"] = {
        str(token): sorted(int(s) for s in bucket) for token, bucket in idxs._postings.items()
    }

    data["search_1_2_top4"] = enc_ranked(idxs.search([1, 2], top_k=4))
    data["search_1_2_top1"] = enc_ranked(idxs.search([1, 2], top_k=1))
    data["search_1_2_top2"] = enc_ranked(idxs.search([1, 2], top_k=2))
    data["search_top0"] = enc_ranked(idxs.search([1, 2], top_k=0))
    data["search_topneg"] = enc_ranked(idxs.search([1, 2], top_k=-2))
    data["search_empty_query"] = enc_ranked(idxs.search([], top_k=4))
    data["search_no_hit"] = enc_ranked(idxs.search([999, 1000], top_k=4))

    # 长度归一：构一个长 span 命中很多、短 span 命中同数量 → 短者分数更高
    idxn = SpanIndex()
    idxn.add_document([1, 1, 1, 1, 1, 1, 1, 1], span_size=8)  # id0 len8, 8 hits of token1
    idxn.add_document([1, 2], span_size=2)                    # id1 len2, 1 hit of token1
    data["search_normalized"] = enc_ranked(idxn.search([1], top_k=4))

    # 归一化反例：长 span 只中 1 个（1/8） vs 短 span 全中（2/2）→ 短者胜，
    # 证明排序用的是「命中率」而非「命中数」。
    idxn2 = SpanIndex()
    idxn2.add_document([7, 0, 0, 0, 0, 0, 0, 0], span_size=8)  # id0 len8, 1 hit of token7 → 1/8
    idxn2.add_document([7, 7], span_size=2)                     # id1 len2, 2 hits → 2/2
    data["search_normalized2"] = enc_ranked(idxn2.search([7], top_k=4))

    # 未命中 span 分数为 0 被过滤：query 含一个只在 id0 里的词 + 一个到处有的词
    data["search_filter_zero"] = enc_ranked(idxs.search([3, 9], top_k=8))

    # ---------------------------------------------------------- assemble_context
    ctx = assemble_context(sink=[1, 2], retrieved=[[10, 11], [20]], recent=[30, 31, 32])
    data["assemble"] = enc_context(ctx)

    ctx_empty = assemble_context(sink=[], retrieved=[], recent=[])
    data["assemble_empty"] = enc_context(ctx_empty)

    # ---------------------------------------------------------- assemble_from_index
    idxs2, _, _ = build_two_docs()
    ctx2, ranked2 = assemble_from_index(
        idxs2, query=[1, 2], sink=[100], recent=[200, 201], top_k=2
    )
    data["assemble_from_index"] = {
        "ranked": enc_ranked(ranked2),
        "context": enc_context(ctx2),
    }

    # top_k 命中 0 → 只拼 sink+recent
    ctx3, ranked3 = assemble_from_index(
        idxs2, query=[777], sink=[1], recent=[2], top_k=4
    )
    data["assemble_from_index_nohit"] = {"ranked": enc_ranked(ranked3), "context": enc_context(ctx3)}

    out = Path(__file__).with_name("moe") / "expected_span_index.json"
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print(f"wrote {out}")
    for k in sorted(data):
        print(k, "=", json.dumps(data[k], ensure_ascii=False))


if __name__ == "__main__":
    main()
