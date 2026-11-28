"""moe/olmoe_spec.py 的对照基准（纯标准库）。

原模块唯一的重依赖是 ``from deepinfer.moe.gguf_index import GGUFIndex``，
而 ``gguf_index`` 需要 ``numpy`` + ``gguf``。本机两者都没有，所以先把一个
桩模块塞进 ``sys.modules["deepinfer.moe.gguf_index"]`` 再做 import ——
``olmoe_spec.py`` 开了 ``from __future__ import annotations``，类型注解是字符串、
运行时不会求值，因此桩模块只要提供这个名字就能通过。

``spec_from_gguf`` 实际只用到 index 的两样东西：

* ``index.metadata``：``dict[str, object]``
* ``index.tensor_names(prefix="") -> list[str]``

所以 Aether 侧用一个只含 ``metadata`` 与 ``tensor_names()`` 的结构化接口就能
等价替身，不需要移植 numpy 反量化。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SRC_PATH = ROOT / "deepinfer" / "moe" / "olmoe_spec.py"

# --- 用桩替掉 gguf_index（numpy/gguf 不可用） ------------------------------
_stub = types.ModuleType("deepinfer.moe.gguf_index")


class GGUFIndex:  # noqa: D101 - 仅用于满足注解中的名字
    pass


_stub.GGUFIndex = GGUFIndex
sys.modules["deepinfer.moe.gguf_index"] = _stub

_mod = types.ModuleType("deepinfer.moe.olmoe_spec")
_mod.__file__ = str(_SRC_PATH)
sys.modules["deepinfer.moe.olmoe_spec"] = _mod
exec(compile(_SRC_PATH.read_text(encoding="utf-8"), str(_SRC_PATH), "exec"), _mod.__dict__)

OLMoESpec = _mod.OLMoESpec
spec_from_gguf = _mod.spec_from_gguf


# --- 假 index -------------------------------------------------------------
class FakeIndex:
    """与 GGUFIndex 在 spec_from_gguf 眼里的可观察面完全一致。"""

    def __init__(self, metadata: dict, names: list[str]) -> None:
        self.metadata = metadata
        self._names = list(names)

    def tensor_names(self, prefix: str = "") -> list[str]:
        return sorted(name for name in self._names if name.startswith(prefix))


def enc(value):
    """统一编码：整数/浮点都转成 str，规避 JSON 浮点格式化差异。"""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [enc(x) for x in value]
    return str(value)


# --- 用例素材 -------------------------------------------------------------
BASE_METADATA = {
    "general.architecture": "olmoe",
    "general.name": "OLMoE-test",
    "olmoe.block_count": 4,
    "olmoe.embedding_length": 64,
    "olmoe.feed_forward_length": 128,
    "olmoe.attention.head_count": 16,
    "olmoe.attention.head_count_kv": 16,
    "olmoe.attention.layer_norm_rms_epsilon": 1e-05,
    "olmoe.expert_count": 64,
    "olmoe.expert_used_count": 8,
    "olmoe.context_length": 4096,
    "olmoe.rope.freq_base": 10000.0,
    "olmoe.vocab_size": 50304,
    "tokenizer.ggml.model": "gpt2",
}


def block_names(blocks: int, moe_layers=(), shared_layers=()) -> list[str]:
    """按真实 GGUF 命名习惯造张量名。"""
    names = ["token_embd.weight", "output_norm.weight", "output.weight"]
    for layer in range(blocks):
        names.append(f"blk.{layer}.attn_norm.weight")
        names.append(f"blk.{layer}.attn_q.weight")
        names.append(f"blk.{layer}.ffn_norm.weight")
        if layer in moe_layers:
            names.append(f"blk.{layer}.ffn_gate_exps.weight")
            names.append(f"blk.{layer}.ffn_up_exps.weight")
            names.append(f"blk.{layer}.ffn_down_exps.weight")
        if layer in shared_layers:
            names.append(f"blk.{layer}.ffn_gate_shexp.weight")
    return names


def meta(**overrides):
    values = dict(BASE_METADATA)
    for key, value in overrides.items():
        if value is _DROP:
            values.pop(key, None)
        else:
            values[key] = value
    return values


_DROP = object()

SPEC_CASES: list[tuple[str, dict, list[str]]] = [
    ("happy_all_moe", meta(), block_names(4, moe_layers=range(4))),
    ("gqa_kv4", meta(**{"olmoe.attention.head_count_kv": 4}), block_names(2, moe_layers=range(2))),
    ("kv_zero", meta(**{"olmoe.attention.head_count_kv": 0}), block_names(2, moe_layers=range(2))),
    ("kv_negative", meta(**{"olmoe.attention.head_count_kv": -4}), block_names(2, moe_layers=range(2))),
    ("kv_nondivisible", meta(**{"olmoe.attention.head_count_kv": 3}), block_names(2, moe_layers=range(2))),
    ("kv_greater", meta(**{"olmoe.attention.head_count_kv": 32}), block_names(2, moe_layers=range(2))),
    ("kv_equals_heads", meta(**{"olmoe.attention.head_count_kv": 16}), block_names(1, moe_layers=[0])),
    ("hidden_48_heads_16", meta(**{"olmoe.embedding_length": 48}), block_names(2, moe_layers=[0])),
    ("no_blocks", meta(**{"olmoe.block_count": 0}), block_names(0)),
    ("moe_none", meta(), block_names(4)),
    ("moe_even", meta(), block_names(4, moe_layers=[0, 2])),
    ("moe_odd", meta(), block_names(5, moe_layers=[1, 3])),
    ("moe_all_and_shared", meta(), block_names(3, moe_layers=[0, 1, 2], shared_layers=[1])),
    ("shared_only", meta(), block_names(2, shared_layers=[0])),
    ("vocab_from_tokenizer", meta(**{"olmoe.vocab_size": _DROP, "tokenizer.ggml.vocab_size": 32000}), block_names(2, moe_layers=[0])),
    ("vocab_zero_falls_through", meta(**{"olmoe.vocab_size": 0, "tokenizer.ggml.vocab_size": 32000}), block_names(2, moe_layers=[0])),
    ("vocab_absent", meta(**{"olmoe.vocab_size": _DROP}), block_names(2, moe_layers=[0])),
    ("vocab_tokenizer_zero", meta(**{"olmoe.vocab_size": _DROP, "tokenizer.ggml.vocab_size": 0}), block_names(2, moe_layers=[0])),
    ("rope_int", meta(**{"olmoe.rope.freq_base": 10000}), block_names(2, moe_layers=[0])),
    ("eps_zero", meta(**{"olmoe.attention.layer_norm_rms_epsilon": 0.0}), block_names(2, moe_layers=[0])),
    ("blocks_as_float", meta(**{"olmoe.block_count": 3.0}), block_names(3, moe_layers=[0, 1, 2])),
    ("experts_1", meta(**{"olmoe.expert_count": 1, "olmoe.expert_used_count": 1}), block_names(2, moe_layers=[0])),
    ("no_tensors", meta(), []),
]

ERROR_CASES: list[tuple[str, dict, list[str]]] = [
    ("missing_architecture", meta(**{"general.architecture": _DROP}), block_names(2, moe_layers=[0])),
    ("wrong_architecture_llama", meta(**{"general.architecture": "llama"}), block_names(2, moe_layers=[0])),
    ("wrong_architecture_empty", meta(**{"general.architecture": ""}), block_names(2, moe_layers=[0])),
    # 错误消息里的 {architecture!r} 走 Python repr 引号规则，这四条专门钉它
    ("wrong_architecture_single_quote", meta(**{"general.architecture": "it's"}), block_names(2)),
    ("wrong_architecture_double_quote", meta(**{"general.architecture": 'a"c'}), block_names(2)),
    ("wrong_architecture_both_quotes", meta(**{"general.architecture": "a'b\"c"}), block_names(2)),
    ("wrong_architecture_backslash", meta(**{"general.architecture": "a\\b"}), block_names(2)),
    ("missing_embedding_length", meta(**{"olmoe.embedding_length": _DROP}), block_names(2)),
    ("missing_head_count", meta(**{"olmoe.attention.head_count": _DROP}), block_names(2)),
    ("missing_head_count_kv", meta(**{"olmoe.attention.head_count_kv": _DROP}), block_names(2)),
    ("heads_zero", meta(**{"olmoe.attention.head_count": 0}), block_names(2, moe_layers=[0])),
    ("heads_negative", meta(**{"olmoe.attention.head_count": -8}), block_names(2, moe_layers=[0])),
    ("hidden_not_divisible", meta(**{"olmoe.embedding_length": 100, "olmoe.attention.head_count": 3}), block_names(2, moe_layers=[0])),
    ("missing_block_count", meta(**{"olmoe.block_count": _DROP}), block_names(2)),
    ("missing_expert_count", meta(**{"olmoe.expert_count": _DROP}), block_names(2, moe_layers=[0])),
    ("missing_expert_used_count", meta(**{"olmoe.expert_used_count": _DROP}), block_names(2, moe_layers=[0])),
    ("missing_context_length", meta(**{"olmoe.context_length": _DROP}), block_names(2, moe_layers=[0])),
    ("missing_rope_freq_base", meta(**{"olmoe.rope.freq_base": _DROP}), block_names(2, moe_layers=[0])),
    ("missing_rms_epsilon", meta(**{"olmoe.attention.layer_norm_rms_epsilon": _DROP}), block_names(2, moe_layers=[0])),
    ("missing_architecture_first", meta(**{"general.architecture": _DROP, "olmoe.block_count": _DROP}), []),
]


def _kv_group_size(spec):
    try:
        return {"kind": "int", "value": str(spec.kv_group_size)}
    except Exception as exc:  # noqa: BLE001
        return {"kind": type(exc).__name__, "value": None, "message": str(exc)}


def build_expected() -> dict:
    specs: dict[str, dict] = {}
    inputs: dict[str, dict] = {}

    for tag, metadata, names in SPEC_CASES:
        spec = spec_from_gguf(FakeIndex(metadata, names))
        specs[tag] = {
            "fields": {
                "block_count": enc(spec.block_count),
                "hidden_size": enc(spec.hidden_size),
                "head_count": enc(spec.head_count),
                "head_count_kv": enc(spec.head_count_kv),
                "head_dim": enc(spec.head_dim),
                "expert_count": enc(spec.expert_count),
                "expert_used_count": enc(spec.expert_used_count),
                "context_length": enc(spec.context_length),
                "rope_base": enc(spec.rope_base),
                "rms_eps": enc(spec.rms_eps),
                "vocab_size": enc(spec.vocab_size),
                "moe_layer_indices": enc(list(spec.moe_layer_indices)),
                "has_shared_experts": enc(spec.has_shared_experts),
                "architecture": enc(spec.architecture),
            },
            "is_multi_head": spec.is_multi_head,
            "kv_group_size": _kv_group_size(spec),
        }
        inputs[tag] = {"metadata": metadata, "names": names}

    errors: dict[str, dict] = {}
    for tag, metadata, names in ERROR_CASES:
        try:
            spec_from_gguf(FakeIndex(metadata, names))
        except Exception as exc:  # noqa: BLE001
            errors[tag] = {
                "kind": type(exc).__name__,
                "message": str(exc),
                "exact_message": True,
            }
        else:
            errors[tag] = {"kind": "none", "message": "", "exact_message": True}
        inputs[tag] = {"metadata": metadata, "names": names}

    # 纯属性用例：不经过 GGUF，直接构造 spec，覆盖 kv_group_size 的全部边界
    direct: dict[str, dict] = {}
    for tag, kwargs in {
        "mha": {},
        "gqa_4": {"head_count_kv": 4},
        "gqa_0": {"head_count_kv": 0},
        "gqa_neg": {"head_count_kv": -2},
        "gqa_non_div": {"head_count_kv": 3},
        "gqa_gt_heads": {"head_count_kv": 32},
        "heads_0_kv_0": {"head_count": 0, "head_count_kv": 0},
        "heads_0_kv_1": {"head_count": 0, "head_count_kv": 1},
    }.items():
        base = dict(
            block_count=4,
            hidden_size=64,
            head_count=16,
            head_count_kv=16,
            head_dim=4,
            expert_count=64,
            expert_used_count=8,
            context_length=4096,
            rope_base=10000.0,
            rms_eps=1e-05,
            vocab_size=50304,
            moe_layer_indices=(0, 1, 2, 3),
        )
        base.update(kwargs)
        spec = OLMoESpec(**base)
        direct[tag] = {
            # 这里不 enc()：kwargs 要原样喂回 Aether 侧构造器，必须是数值而不是字符串
            "kwargs": {k: v for k, v in sorted(kwargs.items())},
            "is_multi_head": spec.is_multi_head,
            "kv_group_size": _kv_group_size(spec),
        }

    return {"specs": specs, "errors": errors, "direct": direct, "inputs": inputs}


def main() -> None:
    data = build_expected()
    out = Path(__file__).with_name("expected_olmoe_spec.json")
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    print(f"specs={len(data['specs'])} errors={len(data['errors'])} direct={len(data['direct'])}")
    for tag, case in data["specs"].items():
        fields = case["fields"]
        print(
            f"  {tag:28s} blocks={fields['block_count']:>3s} "
            f"hidden={fields['hidden_size']:>4s} heads={fields['head_count']:>3s}/"
            f"{fields['head_count_kv']:>3s} moe={fields['moe_layer_indices']} "
            f"shexp={fields['has_shared_experts']} vocab={fields['vocab_size']}"
        )


if __name__ == "__main__":
    main()
