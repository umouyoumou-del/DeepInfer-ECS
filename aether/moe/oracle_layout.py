"""moe/layout.py 的对照基准（纯标准库）。

Python 原版只依赖 ``typing``，这里把源码 exec 到独立模块再调用（绕开包
``__init__``）。config 用 ``types.SimpleNamespace`` 构造，与
``tests/moe/test_dense_support.py`` 的 ``_config(**overrides)`` 一致；
Aether 侧同一份 config 以 ``dict`` 形式喂入（SimpleNamespace 的字段一一对应）。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SRC_PATH = ROOT / "deepinfer" / "moe" / "layout.py"

_mod = types.ModuleType("deepinfer.moe.layout")
_mod.__file__ = str(_SRC_PATH)
sys.modules["deepinfer.moe.layout"] = _mod
exec(compile(_SRC_PATH.read_text(encoding="utf-8"), str(_SRC_PATH), "exec"), _mod.__dict__)

routed_expert_count = _mod.routed_expert_count
is_moe_layer = _mod.is_moe_layer
split_layer_indices = _mod.split_layer_indices


def _config(**overrides):
    values = {
        "num_hidden_layers": 6,
        "n_routed_experts": 64,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def _cfg_dict(**overrides) -> dict:
    """与 _config 等价、但去掉 None 之外的字段直接以 dict 呈现。"""
    values = {
        "num_hidden_layers": 6,
        "n_routed_experts": 64,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
    }
    values.update(overrides)
    return values


def build_expected() -> dict:
    cases: dict[str, dict] = {}

    def record(tag: str, **overrides):
        cfg = _config(**overrides)
        dense, moe = split_layer_indices(cfg)
        cases[tag] = {
            "config": _cfg_dict(**overrides),
            "dense": dense,
            "moe": moe,
        }

    # 与 tests/moe/test_dense_support.py 一一对应
    record("default")
    record("first_k_dense_3", first_k_dense_replace=3)
    record("freq_2", moe_layer_freq=2)
    record("dense_only_none", n_routed_experts=None)
    record("dense_only_zero", n_routed_experts=0)

    # 额外边界：缺字段、负专家数、freq=0（or 语义取回 1）、专家数被置负
    edge: dict[str, dict] = {}
    for tag, overrides in {
        "missing_all": {
            "num_hidden_layers": 4,
            "n_routed_experts": None,
            "first_k_dense_replace": None,
            "moe_layer_freq": None,
        },
        "freq_zero": {"moe_layer_freq": 0},
        "freq_neg": {"moe_layer_freq": -3},
        "experts_negative": {"n_routed_experts": -5},
        "first_dense_beyond": {"first_k_dense_replace": 100},
        "no_layers": {"num_hidden_layers": 0},
    }.items():
        cfg = _config(**overrides)
        dense, moe = split_layer_indices(cfg)
        edge[tag] = {"config": _cfg_dict(**overrides), "dense": dense, "moe": moe}

    # is_moe_layer 单点断言（含 freq=2 的正负例）
    is_moe_cases = {}
    for tag, layer_idx, overrides in [
        ("freq2_layer2", 2, {"moe_layer_freq": 2}),
        ("freq2_layer3", 3, {"moe_layer_freq": 2}),
        ("default_layer0", 0, {}),
        ("default_layer1", 1, {}),
        ("dense_only_layer1", 1, {"n_routed_experts": 0}),
    ]:
        is_moe_cases[tag] = {
            "config": _cfg_dict(**overrides),
            "layer_idx": layer_idx,
            "result": is_moe_layer(_config(**overrides), layer_idx),
        }

    # routed_expert_count 单点
    rec_cases = {}
    for tag, overrides in {
        "normal": {},
        "none": {"n_routed_experts": None},
        "zero": {"n_routed_experts": 0},
        "negative": {"n_routed_experts": -5},
        "as_float": {"n_routed_experts": 7.9},
    }.items():
        rec_cases[tag] = {
            "config": _cfg_dict(**overrides),
            "result": routed_expert_count(_config(**overrides)),
        }

    return {
        "split": cases,
        "split_edge": edge,
        "is_moe": is_moe_cases,
        "routed": rec_cases,
    }


def main() -> None:
    data = build_expected()
    out = Path(__file__).with_name("expected_layout.json")
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(data["split"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
