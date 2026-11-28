"""``hugging_face/qwen2_config.py`` 的对照基准（纯标准库）。

原模块只有 24 行，依赖链是：

    qwen2_config  →  deepinfer.model_spec  →  torch（仅 dtype 别名）
                                          →  deepinfer.attrdict

``oracle_model_spec.py`` 已经把 torch / typing_extensions / attrdict 三个桩准备好
了，这里直接复用它的桩，再额外注入一个 ``deepinfer.hugging_face.qwen2_config``
模块名把原版源码 exec 进来——这样基准值就来自**原版那一行 f-string**，而不是
我照抄一遍。

编码约定与 ``oracle_model_spec.enc`` 完全一致（数值 str、容器展开、dtype 走
str()），这样 Aether 侧可以复用同一套 ``enc_str``。

用例覆盖的边界
==============
* ``model_type`` 非 qwen2（``'llama'`` 字符串）；
* ``model_type`` 缺键 → ``hf.get`` 给 ``None`` → 消息里是 ``None``（不是 ``'None'``）；
* ``model_type`` 显式 ``None``；
* ``model_type`` 是数字 ``7`` / 布尔 ``True`` —— 检验 ``!r`` 的数值/布尔形态；
* ``model_type`` 是 ``'qwen2'`` → 走通委托路径，比对整棵 config 树；
* ``hf_path`` 的分隔符形态 —— 原版签名是 ``Path``，``f"{hf_path}"`` 会走
  ``Path.__str__``，在 Windows 上把 ``/`` 翻成 ``\``。那是平台行为而非本模块逻辑，
  所以用例一律用**不含分隔符**的纯文件名，让基准跨平台稳定（Aether 侧
  ``hf_path`` 是 ``str``，本来也不会做这层翻转）。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

# 先跑一遍 model_spec 的基准脚本，它会把 torch / typing_extensions /
# deepinfer.attrdict / deepinfer.model_spec 四个桩全部装进 sys.modules。
import oracle_model_spec

ROOT = Path(__file__).resolve().parents[1]
_SRC_PATH = ROOT / "deepinfer" / "hugging_face" / "qwen2_config.py"

enc = oracle_model_spec.enc
_dtype = oracle_model_spec._dtype

# --- exec 原版 qwen2_config ----------------------------------------------
_pkg = types.ModuleType("deepinfer.hugging_face")
_pkg.__file__ = str(_SRC_PATH.parent / "__init__.py")
sys.modules["deepinfer.hugging_face"] = _pkg

_mod = types.ModuleType("deepinfer.hugging_face.qwen2_config")
_mod.__file__ = str(_SRC_PATH)
sys.modules["deepinfer.hugging_face.qwen2_config"] = _mod
exec(compile(_SRC_PATH.read_text(encoding="utf-8"), str(_SRC_PATH), "exec"), _mod.__dict__)

build_qwen2_model_config = _mod.build_qwen2_model_config


# ---------------------------------------------------------------- 编解码件
def _exc(exc: BaseException) -> dict:
    return {"kind": type(exc).__name__, "message": str(exc)}


def _tree(value) -> dict:
    """把一棵 AttrDict 树拆成 keys / values / mask（与 build 段同构）。"""
    raw = dict(value)
    return {
        "keys": list(raw),
        "values": {k: enc(v) for k, v in raw.items() if k != "sentence_level_mask"},
        "mask": {k: enc(v) for k, v in dict(raw["sentence_level_mask"]).items()},
        "gpt_keys": list(raw["gpt"]),
        "gpt_values": {k: enc(v) for k, v in dict(raw["gpt"]).items()},
    }


# ---------------------------------------------------------------- 用例素材
# 一份完整的 qwen2 config（字段取值与 model_spec 的 FIXTURE_HF 不同，
# 避免「两边碰巧一样」掩盖问题）。
QWEN2_HF: dict = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 96,
    "intermediate_size": 192,
    "num_hidden_layers": 3,
    "num_attention_heads": 6,
    "num_key_value_heads": 3,
    "head_dim": 16,
    "vocab_size": 640,
    "max_position_embeddings": 192,
    "rms_norm_eps": 1e-05,
    "rope_theta": 500000.0,
    "attention_bias": True,
    "attention_dropout": 0.05,
    "hidden_act": "gelu",
    "mlp_type": "geglu",
    "tie_word_embeddings": True,
    "use_sliding_window": True,
    "sliding_window": 2048,
    "bos_token_id": 5,
    "eos_token_id": 6,
}

# (tag, hf, hf_path)
# ``hf_path`` 只用纯文件名：原版是 ``Path``，传 ``ckpt/config.json`` 会被
# ``Path.__str__`` 在 Windows 上翻成 ``ckpt\config.json``，那是平台差异，不该
# 进入基准（Aether 侧 ``hf_path: str`` 原样拼接）。
CASES: list[tuple[str, dict, str]] = [
    ("ok_qwen2", QWEN2_HF, "config.json"),
    ("ok_alt_name", QWEN2_HF, "qwen2-config.json"),
    ("bad_llama", {**QWEN2_HF, "model_type": "llama"}, "config.json"),
    ("bad_gemma2", {**QWEN2_HF, "model_type": "gemma2"}, "model-config.json"),
    ("bad_empty_str", {**QWEN2_HF, "model_type": ""}, "config.json"),
    ("bad_upper", {**QWEN2_HF, "model_type": "Qwen2"}, "config.json"),
    ("bad_qwen2_dot5", {**QWEN2_HF, "model_type": "qwen2.5"}, "config.json"),
    ("bad_int", {**QWEN2_HF, "model_type": 7}, "config.json"),
    ("bad_bool", {**QWEN2_HF, "model_type": True}, "config.json"),
    ("bad_float", {**QWEN2_HF, "model_type": 1.5}, "config.json"),
    ("bad_none", {**QWEN2_HF, "model_type": None}, "config.json"),
    ("bad_quote", {**QWEN2_HF, "model_type": "it's"}, "config.json"),
    ("bad_quote_both", {**QWEN2_HF, "model_type": "a'b\"c"}, "config.json"),
]

# 缺 model_type 的单列用例（要单独删键，不能在 dict 字面量里表达）
MISSING_HF: dict = {k: v for k, v in QWEN2_HF.items() if k != "model_type"}
CASES.append(("bad_missing", MISSING_HF, "config.json"))

# 最小 qwen2（只留必填字段）
MINIMAL_HF: dict = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
    "max_position_embeddings": 64,
}
CASES.append(("ok_minimal", MINIMAL_HF, "mini.json"))


def build_expected() -> dict:
    results: dict = {}
    inputs: dict = {}
    for tag, hf, hf_path in CASES:
        inputs[tag] = {"hf": hf, "hf_path": hf_path}
        try:
            tree = build_qwen2_model_config(dict(hf), Path(hf_path))
        except BaseException as exc:  # noqa: BLE001 —— 异常也是被测结果
            results[tag] = {"ok": False, "error": _exc(exc)}
            continue
        results[tag] = {"ok": True, **_tree(tree)}
    return {"inputs": inputs, "expected": results}


def main() -> None:
    data = build_expected()
    out = Path(__file__).with_name("expected_qwen2_config.json")
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    ok = sum(1 for v in data["expected"].values() if v["ok"])
    bad = len(data["expected"]) - ok
    print(f"wrote {out} cases={len(data['expected'])} ok={ok} err={bad}")


main()