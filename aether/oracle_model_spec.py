"""model_spec.py 的对照基准（纯标准库）。

原模块的两个重依赖都只是**名义上的**：

* ``import torch``：只用在 ``_DTYPE_ALIASES``（6 个别名 → 3 个 dtype 哨兵）、
  ``_dtype()`` 的返回注解、以及 ``ModelSpec.dtype`` 字段默认值 ``torch.float16``。
  逻辑层一次都没调用 torch。
* ``from deepinfer.attrdict import AttrDict``：attrdict 只额外依赖一个
  ``typing_extensions.Self``（见 ``oracle_attrdict.py`` 的说明）。

所以这里注入两个桩模块再 exec 原版源码，就能拿到**逐字节可信**的基准值。
Aether 侧 ``model_spec.ae`` 用同一份 JSON 重放同样的输入，逐字段比对。

编码约定（沿用 oracle_attrdict / oracle_olmoe_spec 的做法）
==========================================================
* int / float 一律 ``str()``：规避 JSON 与 Aether 的浮点格式化差异。
* bool 保持 bool：JSON 侧 ``true/false``，Aether 侧 ``enc_str`` 归一。
* list / tuple 展开成元素编码后的列表。
* 枚举值（dtype）用 ``str(obj)``，即 ``"torch.float16"``。
* 异常也当结果比：``{"kind": "ValueError", "message": ...}``。

已知且**有意保留**的一处差异
============================
``hf["hidden_size"]`` 缺键时 Python 抛 ``KeyError``，其 ``str(e)`` 是 ``repr(key)``
（带引号）。Aether 内建 KeyError 的消息是双引号形态，本移植改为手工构造
``KeyError("'hidden_size'")`` 复刻 Python 文案，因此这里照原样记录 ``str(exc)``。
"""

from __future__ import annotations

import json
import sys
import types
from dataclasses import fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SRC_PATH = ROOT / "deepinfer" / "model_spec.py"


# --- 桩：torch ------------------------------------------------------------
class _Dtype:
    """torch.dtype 的最小替身：只要求 str() 与 repr() 都给出 torch.<name>。"""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:  # noqa: D105
        return "torch." + self.name

    def __str__(self) -> str:  # noqa: D105
        return "torch." + self.name


_torch = types.ModuleType("torch")
_torch.bfloat16 = _Dtype("bfloat16")
_torch.float16 = _Dtype("float16")
_torch.float32 = _Dtype("float32")
_torch.dtype = _Dtype  # 只用于注解求值（本文件没有 from __future__ 之前的注解）
sys.modules["torch"] = _torch

# --- 桩：typing_extensions -----------------------------------------------
if "typing_extensions" not in sys.modules:
    _te = types.ModuleType("typing_extensions")
    _te.Self = object
    sys.modules["typing_extensions"] = _te

# --- 桩：deepinfer.attrdict（直接复用真身，只补 typing_extensions 桩） -----
_src_attrdict = ROOT / "deepinfer" / "attrdict.py"
_attrdict_pkg = types.ModuleType("deepinfer.attrdict")
_attrdict_pkg.__file__ = str(_src_attrdict)
sys.modules["deepinfer.attrdict"] = _attrdict_pkg
exec(
    compile(_src_attrdict.read_text(encoding="utf-8"), str(_src_attrdict), "exec"),
    _attrdict_pkg.__dict__,
)
AttrDict = _attrdict_pkg.AttrDict

# --- exec 原版 model_spec ------------------------------------------------
_mod = types.ModuleType("deepinfer.model_spec")
_mod.__file__ = str(_SRC_PATH)
sys.modules["deepinfer.model_spec"] = _mod
exec(compile(_SRC_PATH.read_text(encoding="utf-8"), str(_SRC_PATH), "exec"), _mod.__dict__)

ModelSpec = _mod.ModelSpec
get_adapter = _mod.get_adapter
supported_families = _mod.supported_families
build_model_config = _mod.build_model_config
load_model_spec = _mod.load_model_spec
_dtype = _mod._dtype
_single_eos = _mod._single_eos


# ---------------------------------------------------------------- 编码器
def enc(value):
    """统一编码：数值转 str，容器展开，dtype 走 str()。

    AttrDict 是 dict 的子类，走 dict 分支递归展开（而不是 str()，那样会得到
    一大段 indent=4 的 JSON 串，既不好读也不好逐键比对）。
    """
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
    if isinstance(value, dict):
        return {k: enc(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [enc(x) for x in value]
    return str(value)


def _exc(exc: BaseException) -> dict:
    return {"kind": type(exc).__name__, "message": str(exc)}


# ---------------------------------------------------------------- 用例素材
# 一份「够用」的 HF config 模板；各用例只覆盖自己关心的键。
BASE_HF: dict = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 512,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}

_DROP = object()


def hf(**overrides) -> dict:
    """基于 BASE_HF 造一份 config；值为 _DROP 表示删掉该键。"""
    values = dict(BASE_HF)
    for key, value in overrides.items():
        if value is _DROP:
            values.pop(key, None)
        else:
            values[key] = value
    return values


def with_base(base: dict, **overrides) -> dict:
    values = dict(base)
    for key, value in overrides.items():
        if value is _DROP:
            values.pop(key, None)
        else:
            values[key] = value
    return values


# 各 family 的基线：**整份 BASE_HF**，只换 model_type / architectures。
# （早前写成两键小字典会让 _base_spec 缺 hidden_size 等键 → 全部 KeyError。）
_LLAMA = hf(model_type="llama", architectures=["LlamaForCausalLM"])
_MISTRAL = hf(model_type="mistral", architectures=["MistralForCausalLM"])
_GEMMA = hf(model_type="gemma", architectures=["GemmaForCausalLM"])
_GEMMA2 = hf(model_type="gemma2", architectures=["Gemma2ForCausalLM"])


# (tag, hf)
PARSE_CASES: list[tuple[str, dict]] = [
    # --- qwen2 ---
    ("qwen2_full", hf()),
    ("qwen2_minimal", hf(architectures=_DROP, num_key_value_heads=_DROP,
                         head_dim=_DROP, hidden_act=_DROP, attention_bias=_DROP,
                         attention_dropout=_DROP, tie_word_embeddings=_DROP,
                         rms_norm_eps=_DROP, rope_theta=_DROP, torch_dtype=_DROP)),
    ("qwen2_bias_default_true", hf(attention_bias=_DROP)),
    ("qwen2_bias_explicit_true", hf(attention_bias=True)),
    ("qwen2_bias_null", hf(attention_bias=None)),
    ("qwen2_kv_equals_heads", hf(num_key_value_heads=4)),
    ("qwen2_kv_gt_heads", hf(num_key_value_heads=8)),  # validate: 不可整除
    ("qwen2_kv_zero", hf(num_key_value_heads=0)),      # ZeroDivisionError 在 validate 前
    ("qwen2_head_dim_zero", hf(head_dim=0)),
    ("qwen2_head_dim_wrong", hf(head_dim=8)),          # validate: hidden != heads*dim
    ("qwen2_hidden_act_gelu", hf(hidden_act="gelu")),
    ("qwen2_hidden_act_gelu_new", hf(hidden_act="gelu_new")),
    ("qwen2_hidden_act_gelu_pytorch_tanh", hf(hidden_act="gelu_pytorch_tanh")),
    ("qwen2_hidden_act_gelu_tanh", hf(hidden_act="gelu_tanh")),
    ("qwen2_hidden_activation_wins", hf(hidden_activation="gelu", hidden_act="silu")),
    ("qwen2_hidden_activation_empty", hf(hidden_activation="", hidden_act="gelu")),
    ("qwen2_hidden_act_relu", hf(hidden_act="relu")),
    ("qwen2_arch_none", hf(architectures=None)),
    ("qwen2_arch_empty_list", hf(architectures=[])),
    ("qwen2_arch_wrong", hf(architectures=["LlamaForCausalLM"])),
    ("qwen2_arch_extra", hf(architectures=["Qwen2ForCausalLM", "Other"])),
    ("qwen2_model_type_wrong", hf(model_type="llama")),
    ("qwen2_model_type_missing", hf(model_type=_DROP)),
    ("qwen2_missing_hidden_size", hf(hidden_size=_DROP)),
    ("qwen2_missing_intermediate", hf(intermediate_size=_DROP)),
    ("qwen2_missing_layers", hf(num_hidden_layers=_DROP)),
    ("qwen2_missing_heads", hf(num_attention_heads=_DROP)),
    ("qwen2_missing_vocab", hf(vocab_size=_DROP)),
    ("qwen2_missing_maxpos", hf(max_position_embeddings=_DROP)),
    ("qwen2_dtype_fp16", hf(torch_dtype="fp16")),
    ("qwen2_dtype_fp32", hf(torch_dtype="fp32")),
    ("qwen2_dtype_float32", hf(torch_dtype="float32")),
    ("qwen2_dtype_upper", hf(torch_dtype="BF16")),
    ("qwen2_dtype_from_dtype_key", hf(torch_dtype=_DROP, dtype="float32")),
    ("qwen2_dtype_none", hf(torch_dtype=None)),
    ("qwen2_dtype_empty", hf(torch_dtype="")),
    ("qwen2_dtype_int8", hf(torch_dtype="int8")),
    ("qwen2_rope_scaling_nonnull", hf(rope_scaling={"type": "linear", "factor": 2.0})),
    ("qwen2_rope_scaling_empty", hf(rope_scaling={})),
    ("qwen2_rope_scaling_null", hf(rope_scaling=None)),
    ("qwen2_swa_on", hf(use_sliding_window=True, sliding_window=4096)),
    ("qwen2_swa_off_but_window", hf(sliding_window=4096)),
    ("qwen2_swa_on_no_window", hf(use_sliding_window=True)),
    ("qwen2_swa_on_window_zero", hf(use_sliding_window=True, sliding_window=0)),
    ("qwen2_swa_null", hf(use_sliding_window=None)),
    ("qwen2_tokens_scalar", hf(bos_token_id=1, eos_token_id=2)),
    ("qwen2_tokens_list", hf(bos_token_id=1, eos_token_id=[2, 3])),
    ("qwen2_tokens_empty_list", hf(eos_token_id=[])),
    ("qwen2_tokens_tuple", hf(eos_token_id=(7, 8))),
    ("qwen2_tokens_string", hf(eos_token_id="5")),
    ("qwen2_tokens_float", hf(eos_token_id=3.9)),
    ("qwen2_tokens_bad_string", hf(eos_token_id="abc")),
    ("qwen2_adapter_path", hf(lora_adapter_path="runs/lora-7")),
    ("qwen2_adapter_path_null", hf(lora_adapter_path=None)),
    ("qwen2_eps_zero", hf(rms_norm_eps=0.0)),
    ("qwen2_heads_zero", hf(num_attention_heads=0, head_dim=16)),  # ZeroDivisionError
    # --- llama ---
    ("llama_minimal", with_base(_LLAMA)),
    ("llama_bias_default_false", with_base(_LLAMA, attention_bias=_DROP)),
    ("llama_bias_true", with_base(_LLAMA, attention_bias=True)),
    ("llama_tie_default_false", with_base(_LLAMA, tie_word_embeddings=_DROP)),
    # --- mistral ---
    ("mistral_no_window", with_base(_MISTRAL)),
    ("mistral_window", with_base(_MISTRAL, sliding_window=8)),
    ("mistral_window_null", with_base(_MISTRAL, sliding_window=None)),
    ("mistral_window_zero", with_base(_MISTRAL, sliding_window=0)),
    ("mistral_window_and_switch", with_base(_MISTRAL, sliding_window=8, use_sliding_window=False)),
    # --- gemma ---
    ("gemma_minimal", with_base(_GEMMA)),
    ("gemma_tie_default_true", with_base(_GEMMA, tie_word_embeddings=_DROP)),
    ("gemma_tie_explicit_false", with_base(_GEMMA, tie_word_embeddings=False)),
    ("gemma_hidden_act_gelu", with_base(_GEMMA, hidden_act="gelu")),
    # --- gemma2 ---
    ("gemma2_full", with_base(_GEMMA2, sliding_window=4096,
                              attn_logit_softcapping=5.0,
                              final_logit_softcapping=10.0,
                              query_pre_attn_scalar=8.0)),
    ("gemma2_no_window", with_base(_GEMMA2)),
    ("gemma2_window_zero", with_base(_GEMMA2, sliding_window=0)),
    ("gemma2_swa_explicit_false", with_base(_GEMMA2, sliding_window=4096,
                                            use_sliding_window=False)),
    ("gemma2_softcap_only_attn", with_base(_GEMMA2, attn_logit_softcapping=50)),
    ("gemma2_softcap_null", with_base(_GEMMA2, attn_logit_softcapping=None,
                                      final_logit_softcapping=None)),
    ("gemma2_qpas_zero", with_base(_GEMMA2, query_pre_attn_scalar=0.0)),
    ("gemma2_odd_layers", with_base(_GEMMA2, num_hidden_layers=3, sliding_window=4096)),
    ("gemma2_one_layer", with_base(_GEMMA2, num_hidden_layers=1, sliding_window=4096)),
]

# get_adapter 的输入（不带完整字段，只看分派）
ADAPTER_CASES: list[dict] = [
    {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]},
    {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
    {"model_type": "mistral", "architectures": ["MistralForCausalLM"]},
    {"model_type": "gemma", "architectures": ["GemmaForCausalLM"]},
    {"model_type": "gemma2", "architectures": ["Gemma2ForCausalLM"]},
    {"model_type": "qwen2"},
    {"architectures": ["Qwen2ForCausalLM"]},
    {"architectures": []},
    {"model_type": "", "architectures": []},
    {},
    {"model_type": "gemma3", "architectures": ["Gemma3ForCausalLM"]},
    {"model_type": "unknown"},
    {"architectures": ["MysteryForCausalLM"]},
    # model_type 认不出、但 architectures 认得出 → 走 architectures 分支
    {"model_type": "custom", "architectures": ["LlamaForCausalLM"]},
    # model_type 与 architectures 互相矛盾 → 先命中 model_type
    {"model_type": "mistral", "architectures": ["Qwen2ForCausalLM"]},
]

# 直接构造 ModelSpec 后调 validate 的用例（覆盖 parse 造不出的非法组合）
BASE_SPEC_KWARGS: dict = {
    "family": "qwen2",
    "architecture": "Qwen2ForCausalLM",
    "model_type": "qwen2",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 512,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "hidden_act": "silu",
    "mlp_type": "swiglu",
    "tie_word_embeddings": False,
}

VALIDATE_CASES: list[tuple[str, dict]] = [
    ("valid_baseline", {}),
    ("hidden_mismatch", {"head_dim": 8}),
    ("heads_not_divisible", {"num_key_value_heads": 3, "hidden_size": 48}),
    ("bad_activation", {"hidden_act": "relu"}),
    ("bad_mlp", {"mlp_type": "relu_mlp"}),
    ("mlp_geglu_ok", {"mlp_type": "geglu", "hidden_act": "gelu"}),
    ("swa_no_window", {"use_sliding_window": True}),
    ("swa_window_zero", {"use_sliding_window": True, "sliding_window": 0}),
    ("swa_window_neg", {"use_sliding_window": True, "sliding_window": -1}),
    ("swa_window_ok", {"use_sliding_window": True, "sliding_window": 1}),
    ("pattern_len_ok", {"sliding_window_pattern": (True, False)}),
    ("pattern_len_bad", {"sliding_window_pattern": (True, False, True)}),
    ("pattern_len_zero", {"sliding_window_pattern": ()}),
    ("qpas_ok", {"query_pre_attn_scalar": 8.0}),
    ("qpas_zero", {"query_pre_attn_scalar": 0.0}),
    ("qpas_neg", {"query_pre_attn_scalar": -1.0}),
    ("rope_scaling_set", {"rope_scaling": {"type": "linear"}}),
    ("rope_scaling_empty", {"rope_scaling": {}}),
    ("rope_scaling_null", {"rope_scaling": None}),
    # 错误优先级：hidden_mismatch 先于 bad_activation
    ("priority_hidden_first", {"head_dim": 8, "hidden_act": "relu"}),
    # heads_not_divisible 先于 bad_activation
    ("priority_div_first", {"num_key_value_heads": 3, "hidden_size": 48,
                            "hidden_act": "relu"}),
]

# 直接构造 ModelSpec 测 num_key_value_groups / to_*_config
DIRECT_CASES: list[tuple[str, dict, dict]] = [
    # (tag, overrides, extra)
    ("plain", {}, {}),
    ("gqa8", {"num_attention_heads": 8, "num_key_value_heads": 1, "head_dim": 8,
              "hidden_size": 64}, {}),
    ("dtype_fp32", {"dtype": _torch.float32}, {}),
    ("dtype_default", {"dtype": _DROP}, {}),  # 走 dataclass 默认 torch.float16
    ("swa_on", {"use_sliding_window": True, "sliding_window": 4096}, {}),
    # ``to_gpt_config`` 的 ``(self.sliding_window or -1, -1)`` 是**真值**判断，
    # 所以 use_sliding_window=True 且 sliding_window=0 时窗口要落回 -1（而不是 0）。
    # 这条必须走 direct：parse 路径上 validate() 会先抛
    # 「sliding_window >= 1」，永远到不了 to_gpt_config。
    ("swa_on_window_zero", {"use_sliding_window": True, "sliding_window": 0}, {}),
    ("swa_window_zero_off", {"sliding_window": 0}, {}),
    ("pattern", {"sliding_window_pattern": (True, False)}, {}),
    ("tokens", {"bos_token_id": 1, "eos_token_id": 2}, {}),
    ("softcaps", {"attn_logit_softcapping": 5.0, "final_logit_softcapping": 10.0,
                  "query_pre_attn_scalar": 8.0}, {}),
    ("gemma_norms", {"rms_norm_weight_offset": 1.0, "embedding_multiplier": 8.0,
                     "sandwich_norm": True}, {}),
    ("adapter_path", {"adapter_path": "runs/a"}, {}),
    ("extra_override", {}, {"attention_type": "custom", "user_tag": "abc"}),
    ("extra_nested", {}, {"nested": {"k": 1}}),
    ("extra_int_zero", {}, {"hc_mult": 7}),
]

# build_model_config / load_model_spec 的 fixture
FIXTURE_HF: dict = hf(hidden_size=128, intermediate_size=256, head_dim=32,
                      num_attention_heads=4, num_key_value_heads=2,
                      num_hidden_layers=4, vocab_size=1024,
                      max_position_embeddings=256, eos_token_id=[1, 2],
                      bos_token_id=0)


def spec_fields(spec) -> dict:
    """把 ModelSpec 的 33 个字段逐个编码（frozen+slots，没有 __dict__）。"""
    out = {}
    for f in fields(ModelSpec):
        out[f.name] = enc(getattr(spec, f.name))
    return out


def build_expected() -> dict:
    data: dict = {}

    # ---- _dtype ----
    dtype_cases = {}
    dtype_values = {}
    dtype_inputs = {}
    for tag, value in [
        ("none", None), ("empty", ""), ("bf16", "bf16"), ("bf16_upper", "BF16"),
        ("bfloat16", "bfloat16"), ("bfloat16_mixed", "Bfloat16"),
        ("fp16", "fp16"), ("float16", "float16"), ("fp16_upper", "FP16"),
        ("fp32", "fp32"), ("float32", "float32"), ("fp32_upper", "FP32"),
        ("zero", 0), ("false", False), ("empty_list", []),
        ("int8", "int8"), ("q4", "q4"), ("trailing_space", "fp16 "),
        ("none_string", "none"),
    ]:
        dtype_values[tag] = value
        dtype_inputs[tag] = value
        try:
            dtype_cases[tag] = {"kind": "ok", "value": enc(_dtype(value))}
        except Exception as exc:  # noqa: BLE001
            dtype_cases[tag] = _exc(exc)
    data["dtype"] = dtype_cases
    data["dtype_inputs"] = dtype_inputs

    # 这两个函数在 Aether 侧是模块私有（``_`` 前缀不可跨模块引用），所以基准
    # 里除了直接用例，还额外打一份「经 parse 走一遍」的输入：把 value 塞进
    # ``torch_dtype`` / ``eos_token_id``，走公开的 get_adapter().parse()。
    data["dtype_via_parse"] = {
        tag: hf(torch_dtype=value) for tag, value in dtype_values.items()
    }

    # ---- _single_eos ----
    eos_cases = {}
    eos_values = {}
    for tag, value in [
        ("none", None), ("int", 1), ("zero", 0), ("neg", -1),
        ("string", "5"), ("string_neg", "-7"), ("bad_string", "abc"),
        ("float_string", "3.7"), ("float", 3.9), ("float_neg", -3.9),
        ("bool_true", True), ("list_one", [9]), ("list_many", [1, 2]),
        ("list_empty", []), ("list_neg", [-1, 2]),
        ("list_strings", ["8", "9"]), ("tuple_one", (7,)), ("tuple_empty", ()),
        ("tuple_many", (7, 8)),
    ]:
        eos_values[tag] = value
        try:
            eos_cases[tag] = {"kind": "ok", "value": enc(_single_eos(value))}
        except Exception as exc:  # noqa: BLE001
            eos_cases[tag] = _exc(exc)
    data["single_eos"] = eos_cases
    data["single_eos_inputs"] = eos_values
    data["eos_via_parse"] = {
        tag: hf(eos_token_id=value) for tag, value in eos_values.items()
    }

    # ---- parse ----
    parses = {}
    parse_inputs = {}
    for tag, cfg in PARSE_CASES:
        # 输入原样写入基准（**不 enc**）：Aether 侧要按真实类型构造 dict，
        # 否则 ``_truthy("0")`` 会变成真、``int("64")`` 多绕一步。
        parse_inputs[tag] = cfg
        try:
            spec = get_adapter(cfg, Path("config.json")).parse(cfg, Path("config.json"))
        except Exception as exc:  # noqa: BLE001
            parses[tag] = {"ok": False, "error": _exc(exc)}
            continue
        parses[tag] = {
            "ok": True,
            "family": spec.family,
            "kv_groups": enc(spec.num_key_value_groups),
            "fields": spec_fields(spec),
            "gpt": {
                "keys": list(spec.to_gpt_config()),
                "values": {
                    k: enc(v) for k, v in dict(spec.to_gpt_config()).items()
                },
            },
            "model_config": {
                "keys": list(spec.to_model_config()),
                "values": {
                    k: enc(v)
                    for k, v in dict(spec.to_model_config()).items()
                    if k != "sentence_level_mask"
                },
                "mask": {
                    k: enc(v)
                    for k, v in dict(spec.to_model_config()["sentence_level_mask"]).items()
                },
            },
        }
    data["parse"] = parses
    data["parse_inputs"] = parse_inputs

    # ---- get_adapter ----
    adapters = {}
    for i, cfg in enumerate(ADAPTER_CASES):
        tag = f"case_{i:02d}"
        try:
            a = get_adapter(cfg, "config.json")
        except Exception as exc:  # noqa: BLE001
            adapters[tag] = {"ok": False, "error": _exc(exc)}
            continue
        adapters[tag] = {
            "ok": True,
            "family": a.family,
            "model_types": list(a.model_types),
            "architectures": list(a.architectures),
            "attention_bias_default": a.attention_bias_default,
        }
    data["adapters"] = adapters
    data["adapter_inputs"] = {f"case_{i:02d}": c for i, c in enumerate(ADAPTER_CASES)}
    data["families"] = supported_families()

    # ---- repr 接缝（_py_repr_tuple / _py_repr_container） ----
    # 这两个在 Python 侧是「复刻内建 repr」的辅助逻辑，**没有同名函数**可调，
    # 所以基准直接取 Python 内建 ``repr()`` 的结果——那才是权威语义。
    # Aether 侧经 repr_tuple_for_test / repr_container_for_test 直接断言。
    #
    # 补这一段的动机：变异测试暴露 ``_py_repr_tuple`` 的单元素分支只被 parse
    # 的报错文案**间接**覆盖，而多元素分支（``('a', 'b')``）一条用例都没有；
    # 两个接缝函数在测试脚本里则是零调用。
    data["reprs"] = {
        "tuple_one": repr(("qwen2",)),
        "tuple_two": repr(("qwen2", "llama")),
        "tuple_three": repr(("gemma", "gemma2", "gemma3")),
        "tuple_quote": repr(("it's",)),
        "tuple_empty": repr(()),
        "container_strs": repr(["a", "b"]),
        "container_str_quote": repr(["it's"]),
        "container_ints": repr([1, 2]),
        "container_floats": repr([1.5, -0.25]),
        "container_bools": repr([True, False]),
        "container_nested": repr({"type": "linear", "factor": 2.0}),
        "container_empty": repr([]),
    }
    data["repr_inputs"] = {
        "tuple_one": ["qwen2"],
        "tuple_two": ["qwen2", "llama"],
        "tuple_three": ["gemma", "gemma2", "gemma3"],
        "tuple_quote": ["it's"],
        "tuple_empty": [],
        "container_strs": ["a", "b"],
        "container_str_quote": ["it's"],
        "container_ints": [1, 2],
        "container_floats": [1.5, -0.25],
        "container_bools": [True, False],
        "container_nested": {"type": "linear", "factor": 2.0},
        "container_empty": [],
    }

    # ---- validate（直接构造） ----
    base = ModelSpec(**BASE_SPEC_KWARGS)
    validates = {}
    for tag, overrides in VALIDATE_CASES:
        spec = replace(base, **overrides)
        try:
            spec.validate()
        except Exception as exc:  # noqa: BLE001
            validates[tag] = {"kind": type(exc).__name__, "message": str(exc)}
        else:
            validates[tag] = {"kind": "ok", "message": ""}
    data["validate"] = validates
    # 输入原样记录（不 enc）：Aether 无 ``replace()``，测试侧要按真实类型
    # 构造 spec，整数写成 "48" 会让 ``hidden_size != heads * head_dim`` 这类
    # 判断失去意义。tuple 落成 JSON 的 list，两侧都当 list 处理。
    data["validate_inputs"] = {
        tag: {k: v for k, v in overrides.items()}
        for tag, overrides in VALIDATE_CASES
    }

    # ---- 直接构造 + to_gpt_config / to_model_config ----
    directs = {}
    direct_inputs = {}
    for tag, overrides, extra in DIRECT_CASES:
        kwargs = dict(BASE_SPEC_KWARGS)
        dropped = []
        for key, value in overrides.items():
            if value is _DROP:
                kwargs.pop(key, None)
                dropped.append(key)
                continue
            kwargs[key] = value
        if extra:
            kwargs["extra"] = dict(extra)
        # 输入侧记录（Aether 无 **kwargs，测试必须按键名显式构造）：
        # torch.dtype 不能进 JSON，单独记成 "$dtype" 名字。
        direct_inputs[tag] = {
            "overrides": {
                k: ({"$dtype": v.name} if isinstance(v, _Dtype) else v)
                for k, v in overrides.items()
                if v is not _DROP
            },
            "dropped": dropped,
            "extra": dict(extra),
        }
        spec = ModelSpec(**kwargs)
        gpt = spec.to_gpt_config()
        mc = spec.to_model_config()
        directs[tag] = {
            "kv_groups": enc(spec.num_key_value_groups),
            "dtype": enc(spec.dtype),
            "gpt_keys": list(gpt),
            "gpt_values": {k: enc(v) for k, v in dict(gpt).items()},
            "mc_keys": list(mc),
            "mc_values": {k: enc(v) for k, v in dict(mc).items()
                          if k != "sentence_level_mask"},
            "mc_mask": {k: enc(v) for k, v in dict(mc["sentence_level_mask"]).items()},
            "fields": spec_fields(spec),
        }
    data["direct"] = directs
    data["direct_inputs"] = direct_inputs

    # ---- build_model_config ----
    built = build_model_config(FIXTURE_HF, "config.json")
    data["build_input"] = FIXTURE_HF
    data["build"] = {
        "keys": list(built),
        "values": {k: enc(v) for k, v in dict(built).items()
                   if k != "sentence_level_mask"},
        "mask": {k: enc(v) for k, v in dict(built["sentence_level_mask"]).items()},
        "gpt_keys": list(built["gpt"]),
        "gpt_values": {k: enc(v) for k, v in dict(built["gpt"]).items()},
    }

    # ---- load_model_spec（从文件读） ----
    fixture_path = Path(__file__).with_name("model_spec_fixture.json")
    fixture_path.write_text(
        json.dumps(FIXTURE_HF, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    loaded = load_model_spec(fixture_path)
    data["load"] = {
        "fields": spec_fields(loaded),
        "kv_groups": enc(loaded.num_key_value_groups),
    }

    return data


def main() -> None:
    data = build_expected()
    out = Path(__file__).with_name("expected_model_spec.json")
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    ok = sum(1 for v in data["parse"].values() if v["ok"])
    bad = len(data["parse"]) - ok
    print(
        f"dtype={len(data['dtype'])} eos={len(data['single_eos'])} "
        f"parse_ok={ok} parse_err={bad} adapters={len(data['adapters'])} "
        f"validate={len(data['validate'])} direct={len(data['direct'])}"
    )
    for tag, case in data["parse"].items():
        if case["ok"]:
            f = case["fields"]
            print(
                f"  {tag:34s} {case['family']:8s} hidden={f['hidden_size']:>4s} "
                f"heads={f['num_attention_heads']:>2s}/{f['num_key_value_heads']:>2s} "
                f"dim={f['head_dim']:>3s} act={f['hidden_act']:9s} "
                f"mlp={f['mlp_type']:6s} kv={case['kv_groups']:>2s} "
                f"swa={f['use_sliding_window']}"
            )
        else:
            err = case["error"]
            print(f"  {tag:34s} !! {err['kind']}: {err['message'][:70]}")


if __name__ == "__main__":
    main()