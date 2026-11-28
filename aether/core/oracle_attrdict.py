"""attrdict.py 的对照基准（纯标准库）。

Python 原版只依赖 ``json`` / ``collections.abc`` / ``typing`` 与
``typing_extensions.Self``（仅出现在注解里，且文件首行有
``from __future__ import annotations``，所以运行期不需要真的装上
typing_extensions）。这里注入一个只含 ``Self`` 的桩模块，再 exec 源码，
绕开 ``deepinfer/__init__.py``。

每个用例 = 一份初始文档 + 一串操作步骤 + 一个探针，跑完把探针结果写成字符串。
Aether 侧 ``test_attrdict.ae`` 用同一份 JSON 重放同样的步骤，逐条比对。

为什么 ``+``/``|`` 的结果用「键排序后的规范化 JSON」而不用 ``repr``：
Python 的 ``merge`` 用 ``frozenset`` 求差集与交集，遍历顺序取决于字符串哈希，
所以合并结果的**键顺序本身就不是确定值**；``repr`` 会把顺序暴露出来，
直接比字符串会随机失败。构造类用例的键顺序是确定的（按插入序），才用 ``repr``。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SRC_PATH = ROOT / "deepinfer" / "attrdict.py"

if "typing_extensions" not in sys.modules:
    _te = types.ModuleType("typing_extensions")
    _te.Self = object
    sys.modules["typing_extensions"] = _te

_mod = types.ModuleType("deepinfer.attrdict")
_mod.__file__ = str(_SRC_PATH)
sys.modules["deepinfer.attrdict"] = _mod
exec(compile(_SRC_PATH.read_text(encoding="utf-8"), str(_SRC_PATH), "exec"), _mod.__dict__)

AttrDict = _mod.AttrDict
merge = _mod.merge


# ---------------------------------------------------------------- 运行器


def _canon(value) -> str:
    """规范化 JSON：键排序、无多余空白，用来抹平 dict 顺序差异。"""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _kind_name(value) -> str:
    if isinstance(value, AttrDict):
        return "AttrDict"
    if isinstance(value, dict):
        return "dict"
    if isinstance(value, list):
        return "list"
    return "other"


def _walk(doc, path):
    cur = doc
    for key in path:
        cur = cur[key]
    return cur


def _apply(doc, steps):
    """按步骤操作文档，返回最终对象（可能是 AttrDict，也可能是 merge 出来的普通 dict）。"""
    d = AttrDict(doc)
    for step in steps:
        op = step["op"]
        if op == "set":
            d[step["key"]] = step["value"]
        elif op == "setattr":
            setattr(d, step["key"], step["value"])
        elif op == "del":
            del d[step["key"]]
        elif op == "delattr":
            delattr(d, step["key"])
        elif op == "setdefault":
            d.setdefault(step["key"], step.get("value"))
        elif op == "update":
            d.update(step["value"])
        elif op == "alias":
            d[step["dst"]] = d[step["src"]]
        elif op == "setpath":
            cur = d
            path = step["path"]
            for key in path[:-1]:
                cur = cur[key]
            cur[path[-1]] = step["value"]
        elif op == "merge_inplace":
            if step["mode"] == "iadd":
                d += step["value"]
            else:
                d |= step["value"]
        elif op == "add":
            d = d + step["value"]
        elif op == "radd":
            d = step["value"] + d
        elif op == "or":
            d = d | step["value"]
        elif op == "ror":
            d = step["value"] | d
        elif op == "merge":
            d = merge(step["left"], step["right"])
        elif op == "copy":
            d = d.copy()
        else:
            raise AssertionError(f"未知 op: {op}")
    return d


def _probe(doc, probe) -> str:
    kind = probe["kind"]
    if kind == "repr":
        return repr(doc)
    elif kind == "type_of_path":
        return _kind_name(_walk(doc, probe.get("path", [])))
    elif kind == "value":
        return _canon(_walk(doc, probe["path"]))
    elif kind == "keys":
        return _canon(list(doc.keys()))
    elif kind == "canon":
        return _canon(dict(doc))
    elif kind == "attr":
        return _canon(getattr(doc, probe["name"]))
    raise AssertionError(f"未知 probe: {kind}")


def _run_case(case) -> dict:
    out = {
        "tag": case["tag"],
        "doc": case["doc"],
        "steps": case["steps"],
        "probe": case["probe"],
    }
    try:
        d = _apply(case["doc"], case["steps"])
        out["result"] = _probe(d, case["probe"])
    except Exception as exc:  # noqa: BLE001 - 要如实记录异常形态
        out["error"] = {"type": type(exc).__name__, "message": str(exc)}
    return out


# ---------------------------------------------------------------- 用例


def _cases() -> list[dict]:
    cases: list[dict] = []

    def case(tag, doc, probe, steps=None):
        cases.append({"tag": tag, "doc": doc, "steps": steps or [], "probe": probe})

    # --- 构造期包裹 ---
    nested = {"a": {"b": {"c": 1}}}
    case("init.repr", nested, {"kind": "repr"})
    case("init.inner_is_attrdict", nested, {"kind": "type_of_path", "path": ["a"]})
    case("init.deep_is_attrdict", nested, {"kind": "type_of_path", "path": ["a", "b"]})
    case("init.root_is_attrdict", nested, {"kind": "type_of_path", "path": []})
    case("init.value_kept", nested, {"kind": "value", "path": ["a", "b", "c"]})
    # 列表里的 dict 不包裹（Python 版只处理直接子值）
    case(
        "init.list_not_wrapped",
        {"lst": [{"x": 1}, {"y": 2}]},
        {"kind": "type_of_path", "path": ["lst"]},
    )

    # --- 读取 ---
    case("getattr.hit", {"a": {"b": 7}}, {"kind": "attr", "name": "a"})
    case("getattr.missing", {"a": 1}, {"kind": "attr", "name": "q"})

    # --- 写入时包裹 ---
    case(
        "setitem.wraps",
        {"k": 0},
        {"kind": "type_of_path", "path": ["n"]},
        steps=[{"op": "set", "key": "n", "value": {"deep": {"x": 1}}}],
    )
    case(
        "setitem.wraps_deep",
        {"k": 0},
        {"kind": "type_of_path", "path": ["n", "deep"]},
        steps=[{"op": "set", "key": "n", "value": {"deep": {"x": 1}}}],
    )
    case(
        "setattr.wraps",
        {"k": 0},
        {"kind": "type_of_path", "path": ["n"]},
        steps=[{"op": "setattr", "key": "n", "value": {"x": 1}}],
    )
    case(
        "update.wraps",
        {"k": 0},
        {"kind": "type_of_path", "path": ["n"]},
        steps=[{"op": "update", "value": {"n": {"x": 1}}}],
    )
    case(
        "setdefault.new_wraps",
        {"k": 0},
        {"kind": "type_of_path", "path": ["n"]},
        steps=[{"op": "setdefault", "key": "n", "value": {"x": 1}}],
    )
    case(
        "setdefault.keeps_existing",
        {"n": {"x": 1}},
        {"kind": "canon"},
        steps=[{"op": "setdefault", "key": "n", "value": {"y": 2}}],
    )
    case(
        "setdefault.none_default",
        {"k": 0},
        {"kind": "canon"},
        steps=[{"op": "setdefault", "key": "n"}],
    )

    # --- 引用保持：同一份内层对象被两个键共享，改一个另一个跟着变 ---
    case(
        "ref.preserved_on_write",
        {"i": {"v": 1}},
        {"kind": "value", "path": ["j", "v"]},
        steps=[
            {"op": "alias", "src": "i", "dst": "j"},
            {"op": "setpath", "path": ["i", "v"], "value": 9},
        ],
    )

    # --- 删除 ---
    case(
        "delitem.ok",
        {"a": 1, "b": 2},
        {"kind": "keys"},
        steps=[{"op": "del", "key": "a"}],
    )
    case(
        "delattr.ok",
        {"a": 1, "b": 2},
        {"kind": "keys"},
        steps=[{"op": "delattr", "key": "b"}],
    )
    case(
        "delattr.missing",
        {"a": 1},
        {"kind": "keys"},
        steps=[{"op": "delattr", "key": "q"}],
    )

    # --- merge（模块级函数）---
    merge_cases = {
        "flat_disjoint": ({"a": 1}, {"b": 2}),
        "flat_overlap": ({"a": 1}, {"a": 2}),
        "nested_overlap": ({"a": {"x": 1, "y": 2}}, {"a": {"y": 3, "z": 4}}),
        "left_map_right_scalar": ({"a": {"x": 1}}, {"a": 5}),
        "left_scalar_right_map": ({"a": 5}, {"a": {"x": 1}}),
        "empty_left": ({}, {"a": {"x": 1}}),
        "empty_right": ({"a": {"x": 1}}, {}),
        "deep_three": (
            {"a": {"b": {"c": 1, "d": 2}}},
            {"a": {"b": {"d": 3, "e": 4}}},
        ),
    }
    for tag, (left, right) in merge_cases.items():
        case(
            f"merge.{tag}",
            {"_": None},
            {"kind": "canon"},
            steps=[{"op": "merge", "left": left, "right": right}],
        )

    # --- + / | ---
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    case(
        "add.recursive",
        base,
        {"kind": "canon"},
        steps=[{"op": "add", "value": {"a": {"y": 9, "z": 8}, "c": 4}}],
    )
    case(
        "add.result_is_attrdict",
        base,
        {"kind": "type_of_path", "path": []},
        steps=[{"op": "add", "value": {"c": 4}}],
    )
    case(
        "add.nested_still_wrapped",
        base,
        {"kind": "type_of_path", "path": ["a"]},
        steps=[{"op": "add", "value": {"a": {"y": 9}}}],
    )
    case(
        "radd.recursive",
        base,
        {"kind": "canon"},
        steps=[{"op": "radd", "value": {"a": {"y": 9, "z": 8}, "c": 4}}],
    )
    case(
        "or.shallow",
        base,
        {"kind": "canon"},
        steps=[{"op": "or", "value": {"a": {"z": 8}}}],
    )
    case(
        "or.result_is_attrdict",
        base,
        {"kind": "type_of_path", "path": []},
        steps=[{"op": "or", "value": {"c": 4}}],
    )
    case(
        "ror.shallow",
        base,
        {"kind": "canon"},
        steps=[{"op": "ror", "value": {"a": {"z": 8}, "c": 4}}],
    )

    # --- 就地合并 ---
    case(
        "iadd.inplace",
        base,
        {"kind": "canon"},
        steps=[{"op": "merge_inplace", "mode": "iadd", "value": {"a": {"y": 9}}}],
    )
    case(
        "ior.inplace",
        base,
        {"kind": "canon"},
        steps=[{"op": "merge_inplace", "mode": "ior", "value": {"a": {"z": 8}}}],
    )

    # --- copy 是浅拷贝：顶层独立、内层共享 ---
    case(
        "copy.top_independent",
        {"a": {"x": 1}},
        {"kind": "keys"},
        steps=[{"op": "copy"}, {"op": "set", "key": "z", "value": 1}],
    )
    case(
        "copy.nested_shared",
        {"a": {"x": 1}},
        {"kind": "value", "path": ["a", "x"]},
        steps=[{"op": "copy"}, {"op": "setpath", "path": ["a", "x"], "value": 42}],
    )
    case(
        "copy.is_attrdict",
        {"a": {"x": 1}},
        {"kind": "type_of_path", "path": []},
        steps=[{"op": "copy"}],
    )

    # --- repr 缩进格式 ---
    case(
        "repr.nested_indent",
        {"name": "demo", "nested": {"n": 5, "arr": [1, 2]}, "flag": True},
        {"kind": "repr"},
    )

    return cases


def build_expected() -> dict:
    return {"cases": [_run_case(c) for c in _cases()]}


def main() -> None:
    data = build_expected()
    out = Path(__file__).with_name("expected_attrdict.json")
    # 这里**不能** sort_keys=True：doc 的键顺序参与 repr 期望值，
    # 排序会把用例里刻意安排的插入顺序打乱，导致 repr 对比无意义。
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    total = len(data["cases"])
    errors = sum(1 for c in data["cases"] if "error" in c)
    print(f"wrote {out}  cases={total} errors={errors}")
    for c in data["cases"]:
        got = c.get("result") or c.get("error")
        print(f"  {c['tag']} -> {got}")


if __name__ == "__main__":
    main()
