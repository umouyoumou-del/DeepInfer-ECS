"""``deepinfer/model_probe.py`` 的 oracle：exec 原版源码生成 Aether 侧基准（P11）。

``probe_model`` 有两条依赖：

* ``deepinfer.quantization.formats.detect_source_format``（P1 已移植）。复用
  ``quantization/oracle_formats.py`` 的加载方式：它注入同一个最小 ``safetensors.safe_open``
  替身（本机没装 safetensors），再把原版 formats.py exec 进 ``deepinfer.quantization.formats``。
  直接 import 它即可，两轮用的是同一份替身。
* 函数体里**延迟** import 的 ``deepinfer.hugging_face.load_hf_model_config``，即
  ``deepinfer/hugging_face/config.py``：架构校验 → ``ModelRegistry`` 支持表 → qwen2 族委托
  ``deepinfer.model_spec.build_model_config``（P2 已移植）/ ``deepseek_v41`` 走它自己的 330 行
  构建器。全部走**真实**的 import 机制加载（``hugging_face/__init__.py`` 的惰性
  ``__getattr__``、``model_executor/models/__init__.py`` 的静态 ``_MODELS`` 表都是原文），
  只装两个桩：

  - ``torch``：三个 dtype 哨兵（与 ``oracle_model_spec.py`` 同形，``str()`` 给 ``torch.<名>``）
    + 一个空的 ``torch.nn``（``models/__init__.py`` 顶上 ``from torch import nn``，只用于注解）；
  - ``typing_extensions.Self``（attrdict 只用它做注解）。

  ``deepinfer.quantization`` 包本身（``__init__.py`` 会拖进 torch 的 convert / pack）从不执行。

输出 ``expected_model_probe.json``。编码：

* 夹具树在一个临时根目录下现建，根换成 ``{ROOT}``；基准里带着每个夹具文件的原始字节
  （文本原样、二进制 base64），Aether 侧按它在自己的临时根下重建同一棵树；
* ``probe_model`` 的结果按键拆开比：``keys``（键序）+ 每个键的 ``json.dumps(值, ensure_ascii=False)``；
  抛异常时是 ``ERR:<类名>:<消息>``；
* ``load_hf_model_config`` 直接调用的结果树用 ``enc_tree``（区分 AttrDict / dict / list / tuple /
  dtype，键用 ``repr``，浮点用位模式），按顶层键拆开比。
"""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import shutil
import struct
import sys
import tempfile
import types
from pathlib import Path

# 加载原版时不要往 deepinfer/ 下写 .pyc：基准侧不在只读的 Python 树里留任何东西。
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent             # aether/
REPO = HERE.parent
OUT = HERE / "expected_model_probe.json"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# ------------------------------------------------------------------ 桩


class _Dtype:
    """torch.dtype 的最小替身（与 oracle_model_spec.py 同形）。"""

    def __init__(self, name: str) -> None:
        self.name = name

    def __str__(self) -> str:
        return "torch." + self.name

    def __repr__(self) -> str:
        return "torch." + self.name


_torch = types.ModuleType("torch")
for _name in ("float16", "bfloat16", "float32"):
    setattr(_torch, _name, _Dtype(_name))
_torch.dtype = _Dtype
_nn = types.ModuleType("torch.nn")


class _Module:                                       # 只用于 models/__init__.py 的返回注解
    pass


_nn.Module = _Module
_torch.nn = _nn
sys.modules["torch"] = _torch
sys.modules["torch.nn"] = _nn

if "typing_extensions" not in sys.modules:
    _te = types.ModuleType("typing_extensions")
    _te.Self = object
    sys.modules["typing_extensions"] = _te


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# formats：沿用 P1 oracle 的替身与加载（它在 import 时只注册模块，不写任何文件）。
_load_by_path("_oracle_formats_p1", HERE / "quantization" / "oracle_formats.py")
import deepinfer.model_probe as mp                  # noqa: E402  —— 原版
from deepinfer.attrdict import AttrDict             # noqa: E402
from deepinfer.hugging_face import load_hf_model_config   # noqa: E402  —— 走原版的惰性 __getattr__
from deepinfer.model_executor.models import ModelRegistry  # noqa: E402

SOURCES = [
    "deepinfer/model_probe.py",
    "deepinfer/hugging_face/__init__.py",
    "deepinfer/hugging_face/config.py",
    "deepinfer/model_executor/models/__init__.py",
    "deepinfer/model_spec.py",
    "deepinfer/attrdict.py",
    "deepinfer/quantization/formats.py",
]


# ------------------------------------------------------------------ 编码


def f_hex(x: float) -> str:
    return struct.pack("<d", x).hex()


def enc_tree(v) -> str:
    """load_hf_model_config 结果树的规范编码（两侧逐字同构）。"""
    if isinstance(v, AttrDict):
        return "A{" + ", ".join(f"{repr(k)}: {enc_tree(x)}" for k, x in v.items()) + "}"
    if isinstance(v, dict):
        return "D{" + ", ".join(f"{repr(k)}: {enc_tree(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(enc_tree(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(enc_tree(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, _Dtype):
        return "dtype:" + v.name
    if v is None:
        return "None"
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "f:" + f_hex(v)
    if isinstance(v, str):
        return repr(v)
    raise TypeError(f"enc_tree: unexpected {type(v).__name__}")


class Fixtures:
    """在临时根下建夹具，同时记下每个条目的原始字节供 Aether 侧重建。"""

    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="oracle-model-probe-"))
        self.entries: list[dict] = []

    def dir(self, rel: str) -> None:
        (self.root / rel).mkdir(parents=True, exist_ok=True)
        self.entries.append({"kind": "dir", "path": rel})

    def text(self, rel: str, content: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode("utf-8"))
        self.entries.append({"kind": "text", "path": rel, "text": content})

    def binary(self, rel: str, data: bytes) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        self.entries.append({"kind": "bin", "path": rel, "b64": base64.b64encode(data).decode("ascii")})

    def json(self, rel: str, obj) -> None:
        self.text(rel, json.dumps(obj))

    def scrub(self, s: str) -> str:
        return s.replace(str(self.root), "{ROOT}")


def outcome_report(fx: Fixtures, raw_input: str) -> dict:
    """probe_model 的结果：成功时按键拆开，失败时给 ERR 串。"""
    try:
        report = mp.probe_model(str(fx.root) + "/" + raw_input)
    except Exception as exc:                          # noqa: BLE001
        return {"error": f"ERR:{type(exc).__name__}:{fx.scrub(str(exc))}"}
    return {
        "keys": list(report.keys()),
        "values": {k: fx.scrub(json.dumps(v, ensure_ascii=False)) for k, v in report.items()},
    }


def outcome_tree(fx: Fixtures, rel_config: str) -> dict:
    try:
        cfg = load_hf_model_config(fx.root / rel_config)
    except Exception as exc:                          # noqa: BLE001
        return {"error": f"ERR:{type(exc).__name__}:{fx.scrub(str(exc))}"}
    return {"keys": list(cfg.keys()), "values": {k: fx.scrub(enc_tree(v)) for k, v in cfg.items()}}


# ------------------------------------------------------------------ 配置模板

QWEN2 = {
    "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_size": 64,
    "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
    "num_key_value_heads": 2, "vocab_size": 256, "max_position_embeddings": 512,
    "rms_norm_eps": 1e-06, "rope_theta": 10000.0, "torch_dtype": "bfloat16",
    "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": False,
}
FAMILIES = {
    "llama": ("LlamaForCausalLM", "llama"),
    "mistral": ("MistralForCausalLM", "mistral"),
    "gemma": ("GemmaForCausalLM", "gemma"),
    "gemma2": ("Gemma2ForCausalLM", "gemma2"),
}
DSV41 = {
    "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dtype": "bfloat16",
    "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2,
    "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4", "activation_scheme": "dynamic",
                            "weight_block_size": [32, 32], "scale_fmt": "ue8m0"},
    "vision_config": {"hidden_size": 32, "downsample_ratio": 2},
    "text_config": {
        "hidden_act": "silu", "attention_bias": False, "attention_dropout": 0.0, "num_key_value_heads": 1,
        "num_hidden_layers": 4, "num_nextn_predict_layers": 1,
        "candidate_source_layer_id": 2, "candidate_topk_blocks": 8, "candidate_block_size": 64,
        "index_source_layer_ids": [2, 0], "kv_source_layer_ids": [0, 1, 3],
        "hidden_size": 64, "num_attention_heads": 4, "vocab_size": 1000, "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-06, "swiglu_limit": 7.0, "tie_word_embeddings": False, "sliding_window": 128,
        "rope_theta": 10000.0, "q_lora_rank": 32, "head_dim": 48, "qk_rope_head_dim": 16,
        "o_lora_rank": 32, "o_groups": 2, "hc_mult": 2, "hc_eps": 1e-06, "hc_sinkhorn_iters": 3,
        "compress_ratios": [0, 4, 1, 0, 0], "compress_rope_theta": 160000.0, "index_topk": 64,
        "index_n_heads": 2, "index_head_dim": 16,
        "rope_scaling": {"original_max_position_embeddings": 4096, "factor": 4.0, "beta_fast": 32, "beta_slow": 1},
        "moe_intermediate_size": 96, "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
        "routed_scaling_factor": 2.5, "scoring_func": "sigmoid", "norm_topk_prob": True, "topk_method": "noaux_tc",
        "dspark_block_size": 4, "dspark_target_layer_ids": [1, 3], "dspark_markov_rank": 8,
        "dspark_noise_token_id": 3, "dspark_n_routed_experts": 4, "dspark_num_experts_per_tok": 1,
        "engram_layer_ids": [1], "engram_max_ngram_size": 3, "engram_vocab_size": 500, "engram_n_heads": 2,
        "engram_head_dim": 8, "engram_pad_token_id": 0, "engram_compressed_vocab_size": 100,
    },
}

_DELETE = object()


def variant(base: dict, **edits) -> dict:
    """深拷贝后按 "a.b.c" 路径改写；值为 _DELETE 表示删掉该键。"""
    out = copy.deepcopy(base)
    for dotted, value in edits.items():
        parts = dotted.split("__")
        node = out
        for p in parts[:-1]:
            node = node[p]
        if value is _DELETE:
            node.pop(parts[-1], None)
        else:
            node[parts[-1]] = value
    return out


# deepseek_v41 变体：有效的（树逐键比）+ 每条校验 / 取值各一条无效的（错误顺序比）。
DS_VARIANTS = {
    "ds_full": DSV41,
    "ds_lean": variant(DSV41, text_config__candidate_source_layer_id=None, text_config__rope_scaling=_DELETE,
                       text_config__engram_layer_ids=[], text_config__num_nextn_predict_layers=_DELETE,
                       text_config__compress_ratios=[1, 4, 0, 4], text_config__index_k_source_layer_ids=[3, 1],
                       text_config__use_fp4_sparse_kv=False, text_config__hc_shifted=False,
                       text_config__dspark_target_attn_input=False),
    # Python 相等语义：0 == False、0 == 0.0、1.0 == 1、[32.0, 32] == [32, 32] 都成立，校验放行，原值进树。
    "ds_py_equality": variant(DSV41, text_config__attention_bias=0, text_config__attention_dropout=0,
                              text_config__num_key_value_heads=1.0,
                              quantization_config__weight_block_size=[32.0, 32],
                              text_config__compress_ratios=[0.0, 4, True, 0, 0]),
    # list(str) 是字符列表；engram_layer_ids 是非空串也算真。
    "ds_str_lists": variant(DSV41, text_config__dspark_target_layer_ids="13", text_config__engram_layer_ids="1",
                            text_config__engram_compressed_vocab_size=0),
    "ds_no_text_config": variant(DSV41, text_config=_DELETE),
    "ds_bad_act": variant(DSV41, text_config__hidden_act="gelu"),
    "ds_bad_bias": variant(DSV41, text_config__attention_bias=True),
    "ds_bad_dropout": variant(DSV41, text_config__attention_dropout=0.1),
    "ds_bad_kv_heads": variant(DSV41, text_config__num_key_value_heads=2),
    "ds_missing_act": variant(DSV41, text_config__hidden_act=_DELETE),
    "ds_bad_dtype": variant(DSV41, dtype="float16"),
    "ds_missing_dtype": variant(DSV41, dtype=_DELETE),
    "ds_no_quant": variant(DSV41, quantization_config=_DELETE),
    "ds_bad_quant_method": variant(DSV41, quantization_config__quant_method="int8"),
    "ds_bad_expert_dtype": variant(DSV41, quantization_config__expert_dtype="fp8"),
    "ds_bad_scheme": variant(DSV41, quantization_config__activation_scheme="static"),
    "ds_bad_block": variant(DSV41, quantization_config__weight_block_size=[16, 16]),
    "ds_bad_scale_fmt": variant(DSV41, quantization_config__scale_fmt=None),
    "ds_missing_layers": variant(DSV41, text_config__num_hidden_layers=_DELETE),
    "ds_missing_candidate": variant(DSV41, text_config__candidate_source_layer_id=_DELETE),
    "ds_empty_index_ids": variant(DSV41, text_config__index_source_layer_ids=[]),
    "ds_no_vision": variant(DSV41, vision_config=_DELETE),
    "ds_vision_no_ratio": variant(DSV41, vision_config__downsample_ratio=_DELETE),
    "ds_missing_vocab": variant(DSV41, text_config__vocab_size=_DELETE),
    "ds_no_prefill_layer": variant(DSV41, text_config__compress_ratios=[0, 4, 4, 0, 0]),
    "ds_ratio_len_mismatch": variant(DSV41, text_config__compress_ratios=[0, 1, 0]),
    "ds_missing_index_topk": variant(DSV41, text_config__index_topk=_DELETE),
    "ds_yarn_missing_beta": variant(DSV41, text_config__rope_scaling={"original_max_position_embeddings": 4096,
                                                                       "factor": 4.0, "beta_slow": 1}),
    "ds_missing_moe": variant(DSV41, text_config__topk_method=_DELETE),
    "ds_missing_pad": variant(DSV41, pad_token_id=_DELETE),
    "ds_engram_missing_vocab": variant(DSV41, text_config__engram_vocab_size=_DELETE),
    "ds_missing_bos": variant(DSV41, bos_token_id=_DELETE),
}


def build(fx: Fixtures) -> dict:
    probe_cases: list[dict] = []

    def probe(name: str, raw_input: str) -> None:
        probe_cases.append({"name": name, "input": raw_input, **outcome_report(fx, raw_input)})

    # -- 路径不存在 / 单个 .gguf 文件 / 普通文件
    probe("missing", "missing/nope")
    for name, fname in (("gg_file", "m.gguf"), ("gg_upper", "M.GGUF"), ("gg_tar", "x.tar.gguf"),
                        ("gg_dotname", ".gguf"), ("gg_trailing_dot", "a.gguf."), ("plain_file", "weights.bin")):
        fx.binary(f"{name}/{fname}", b"GGUF\x03\x00\x00\x00")
        probe(name, f"{name}/{fname}")
    # -- 目录里找 .gguf：恰好一个才算；大小写敏感；点文件与目录都算候选
    fx.binary("gd_one/model.gguf", b"GGUF")
    fx.text("gd_one/README.md", "noise")
    probe("gd_one", "gd_one")
    fx.binary("gd_two/a.gguf", b"GGUF")
    fx.binary("gd_two/b.gguf", b"GGUF")
    probe("gd_two", "gd_two")
    fx.binary("gd_upper/A.GGUF", b"GGUF")
    probe("gd_upper", "gd_upper")
    fx.binary("gd_hidden/.h.gguf", b"GGUF")
    probe("gd_hidden", "gd_hidden")
    fx.dir("gd_subdir/sub.gguf")
    probe("gd_subdir", "gd_subdir")
    fx.binary("gd_with_config/m.gguf", b"GGUF")
    fx.json("gd_with_config/config.json", QWEN2)
    probe("gd_with_config", "gd_with_config")
    # -- config.json 缺失 / 无效 / 不是对象 / 空对象 / BOM / 是个目录
    fx.dir("cfg_none")
    probe("cfg_none", "cfg_none")
    for name, content in (("cfg_bad", "{bad"), ("cfg_list", "[1, 2]"), ("cfg_empty", "{}"),
                          ("cfg_str", "\"x\""), ("cfg_bom", "﻿{\"model_type\": \"qwen2\"}")):
        fx.text(f"{name}/config.json", content)
        probe(name, name)
    fx.dir("cfg_dir/config.json")
    probe("cfg_dir", "cfg_dir")
    # -- architectures / model_type 的 Python 取值语义（其余字段缺省 → hf_dense + load_hf 报错）
    arch_values = {
        "arch_missing": _DELETE, "arch_empty_list": [], "arch_two": ["A", "B"], "arch_null": None,
        "arch_str": "Qwen2ForCausalLM", "arch_int_item": [1], "arch_null_item": [None],
        "arch_bool_item": [True], "arch_list_item": [[1, 2]], "arch_dict_item": [{"a": 1}],
        "arch_float_item": [1.5], "arch_dict": {"a": 1}, "arch_empty_dict": {}, "arch_zero": 0,
        "arch_int": 5, "arch_bool": True, "arch_float": 1.5, "arch_empty_str": "", "arch_cjk": "中文",
        "arch_unknown": ["FooForCausalLM"],
        # repr 的逐字节边界（P11 补库 str.pyrepr 的验收点）：引号选择、ASCII 控制符、非 ASCII 不可打印字符
        "arch_quote": ["it's"], "arch_ctrl": ["a\tb\x01\x7f\\"],
        "arch_unicode": ["x\x85\u2028\u00ad\U000e0001\u4e2d\u00e9"], "arch_two_ctrl": ["a\x01", "b'"],
    }
    for name, value in arch_values.items():
        cfg = {"model_type": "qwen2"} if value is _DELETE else {"architectures": value, "model_type": "qwen2"}
        fx.json(f"{name}/config.json", cfg)
        probe(name, name)
    for name, value in {"mt_missing": _DELETE, "mt_null": None, "mt_int": 5, "mt_bool": True,
                        "mt_list": ["x"], "mt_float": 1.0, "mt_phi": "phi"}.items():
        cfg = {"architectures": ["Qwen2ForCausalLM"]}
        if value is not _DELETE:
            cfg["model_type"] = value
        fx.json(f"{name}/config.json", cfg)
        probe(name, name)
    # -- 合法 qwen2 族
    fx.json("qwen2_ok/config.json", QWEN2)
    probe("qwen2_ok", "qwen2_ok")
    for fam, (arch, mt) in FAMILIES.items():
        fx.json(f"fam_{fam}/config.json", variant(QWEN2, architectures=[arch], model_type=mt))
        probe(f"fam_{fam}", f"fam_{fam}")
    fx.json("qwen2_swa/config.json", variant(QWEN2, use_sliding_window=True, sliding_window=64))
    probe("qwen2_swa", "qwen2_swa")
    fx.json("qwen2_rope_scaling/config.json", variant(QWEN2, rope_scaling={"type": "linear", "factor": 2.0}))
    probe("qwen2_rope_scaling", "qwen2_rope_scaling")
    fx.json("qwen2_no_hidden/config.json", variant(QWEN2, hidden_size=_DELETE))
    probe("qwen2_no_hidden", "qwen2_no_hidden")
    # -- 路径规范化（str(Path(...))）：结尾斜杠、双斜杠、./、/.
    for name, raw in (("norm_trailing", "qwen2_ok/"), ("norm_double", "qwen2_ok//"), ("norm_dot", "./qwen2_ok"),
                      ("norm_dot_tail", "qwen2_ok/."), ("norm_gguf_double", "gg_file//m.gguf")):
        probe(name, raw)
    # -- manifest
    for name, manifest in (("man_v1", {"format": "deepinfer_w4a16_v1", "layers": 2}),
                           ("man_exact", {"format": "deepinfer_w4a16"}), ("man_case", {"format": "DeepInfer_W4A16"}),
                           ("man_null", {"format": None}), ("man_int", {"format": 5}), ("man_list", ["deepinfer_w4a16"])):
        fx.json(f"{name}/config.json", QWEN2)
        fx.json(f"{name}/manifest.json", manifest)
        probe(name, name)
    fx.json("man_bad/config.json", QWEN2)
    fx.text("man_bad/manifest.json", "{nope")
    probe("man_bad", "man_bad")
    # -- tokenizer 文件与 chat_template 的真值
    fx.json("tok_all/config.json", QWEN2)
    for fname in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json",
                  "vocab.json", "merges.txt"):
        fx.text(f"tok_all/{fname}", "{}")
    probe("tok_all", "tok_all")
    fx.json("tok_some/config.json", QWEN2)
    fx.text("tok_some/merges.txt", "a b")
    fx.text("tok_some/tokenizer.json", "{}")
    fx.dir("tok_some/vocab.json")
    probe("tok_some", "tok_some")
    for name, tmpl in (("ct_empty", ""), ("ct_text", "{{ messages }}"), ("ct_null", None), ("ct_list0", []),
                       ("ct_list1", [1]), ("ct_dict0", {}), ("ct_zero", 0), ("ct_one", 1), ("ct_false", False),
                       ("ct_true", True), ("ct_fzero", 0.0)):
        fx.json(f"{name}/config.json", QWEN2)
        fx.json(f"{name}/tokenizer_config.json", {"chat_template": tmpl})
        probe(name, name)
    # -- 文本解码（原版 read_text(encoding="utf-8")）：BOM 保留 → 解析失败给 {}；非法 UTF-8 → UnicodeDecodeError
    #    不被 except (OSError, JSONDecodeError) 接住、一路抛出 probe_model；CRLF 只是空白。
    fx.binary("cfg_bad_utf8/config.json", b"\xff{}")
    probe("cfg_bad_utf8", "cfg_bad_utf8")
    fx.json("man_bad_utf8/config.json", QWEN2)
    fx.binary("man_bad_utf8/manifest.json", b'{"format": "\xe4\x41"}')
    probe("man_bad_utf8", "man_bad_utf8")
    # formats.detect_source_format 也读 manifest.json（同一编解码器）：非 deepinfer 的坏 manifest 两边抛同一条错，
    # 分不出是谁读的。下面两条让 model_probe 自己的那次读决定结果（deepinfer 分支在 formats 之前就返回）。
    fx.json("man_bom/config.json", QWEN2)
    fx.binary("man_bom/manifest.json", b"\xef\xbb\xbf" + json.dumps({"format": "deepinfer_w4a16"}).encode())
    probe("man_bom", "man_bom")
    fx.json("man_w4a16_bad_utf8/config.json", QWEN2)
    fx.binary("man_w4a16_bad_utf8/manifest.json", b'{"format": "deepinfer_w4a16", "note": "\xe4\x41"}')
    probe("man_w4a16_bad_utf8", "man_w4a16_bad_utf8")
    fx.json("tok_cfg_bom/config.json", QWEN2)
    fx.binary("tok_cfg_bom/tokenizer_config.json", b"\xef\xbb\xbf" + json.dumps({"chat_template": "x"}).encode())
    probe("tok_cfg_bom", "tok_cfg_bom")
    fx.json("tok_cfg_bad_utf8/config.json", QWEN2)
    fx.binary("tok_cfg_bad_utf8/tokenizer_config.json", b'{"chat_template": "\xed\xa0\x80"}')
    probe("tok_cfg_bad_utf8", "tok_cfg_bad_utf8")
    fx.json("q_qc_bom/config.json", QWEN2)          # formats._read_json 读它：BOM → {} → hf_dense（不是 GPTQ）
    fx.binary("q_qc_bom/quantize_config.json",
              b"\xef\xbb\xbf" + json.dumps({"bits": 4, "group_size": 32, "quant_method": "gptq"}).encode())
    probe("q_qc_bom", "q_qc_bom")
    fx.json("q_qc_bad_utf8/config.json", QWEN2)     # 解码错误从 detect_source_format 里抛出来，probe 不接
    fx.binary("q_qc_bad_utf8/quantize_config.json", b'{"quant_method": "gptq\xf0\x9f"}')
    probe("q_qc_bad_utf8", "q_qc_bad_utf8")
    fx.binary("cfg_crlf/config.json", json.dumps(QWEN2, indent=1).replace("\n", "\r\n").encode())
    probe("cfg_crlf", "cfg_crlf")
    # -- detect_source_format：GPTQ / AWQ / quantize_config / 别名 / 不支持的方法与位宽 / 只有 safetensors
    quant_cases = {
        "q_gptq": {"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": True}},
        "q_awq": {"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm"}},
        "q_alias": {"quantization_config": {"quant_method": "auto-gptq", "bits": 8, "group_size": 64}},
        "q_unknown": {"quantization_config": {"quant_method": "fp8"}},
        "q_bits3": {"quantization_config": {"quant_method": "gptq", "bits": 3, "group_size": 128}},
        "q_group0": {"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 0}},
    }
    for name, extra in quant_cases.items():
        fx.json(f"{name}/config.json", {**QWEN2, **extra})
        probe(name, name)
    fx.json("q_quantize_config/config.json", QWEN2)
    fx.json("q_quantize_config/quantize_config.json", {"bits": 4, "group_size": 32, "quant_method": "gptq"})
    probe("q_quantize_config", "q_quantize_config")
    header = json.dumps({"model.layers.0.self_attn.q_proj.qweight": {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]}})
    hb = header.encode("utf-8")
    fx.json("q_st_only/config.json", QWEN2)
    fx.binary("q_st_only/model.safetensors", struct.pack("<Q", len(hb)) + hb + b"\x00" * 4)
    probe("q_st_only", "q_st_only")
    # -- deepseek_v41：probe 侧（有效配置 → model_type 的 AttributeError；无效 → 构建器的第一处报错）
    tree_cases: list[dict] = []
    for name, cfg in DS_VARIANTS.items():
        fx.json(f"{name}/config.json", cfg)
        probe(name, name)
        tree_cases.append({"name": name, "config": f"{name}/config.json", **outcome_tree(fx, f"{name}/config.json")})
    # -- load_hf_model_config 直调：qwen2 族的整棵树（委托 model_spec）+ 分派层的各条报错
    for name in ("qwen2_ok", "fam_llama", "fam_mistral", "fam_gemma", "fam_gemma2", "qwen2_swa",
                 "arch_missing", "arch_str", "arch_two", "arch_unknown", "mt_phi", "mt_null", "qwen2_no_hidden",
                 "arch_quote", "arch_ctrl", "arch_unicode", "arch_two_ctrl", "cfg_bad_utf8", "cfg_crlf"):
        tree_cases.append({"name": name, "config": f"{name}/config.json", **outcome_tree(fx, f"{name}/config.json")})

    # -- 纯字符串：str(Path(p)) 与 .suffix
    path_cases = [{"raw": raw, "out": str(Path(raw))} for raw in (
        "/a/b/", "/a//b", "/a/./b", "//a/b", "///a/b", "a/b/..", ".", "", "./x", "x/", "/", "x//y/./z/",
        "./", "a/./", "/./a", "..//x")]
    # pypath 的其余几个函数（P13 起 cli/models 也用）：str(Path(b) / n)、.name、.parent、.stem
    join_cases = [{"base": b, "name": n, "out": str(Path(b) / n)} for b, n in (
        ("/", ".cache"), ("//", "x"), ("/a", "b"), ("a", "/abs"), ("", "x"), (".", "x"), ("/", "/x"), ("a/", "b"),
        ("a//b/", "c/"), ("/a/./b", "./c"), ("x", ""), ("/", ""), ("..", "y"), ("~", "z"))]
    part_cases = [{"raw": r, "name": Path(r).name, "parent": str(Path(r).parent), "stem": Path(r).stem} for r in (
        "/a/b.gguf", "b.gguf", ".gguf", "a.tar.gz", "/", "//", ".", "", "a/b/", "/a", "x.", "..", "a/..", "//x/y.z")]
    suffix_cases = [{"name": n, "out": Path(n).suffix} for n in (
        "m.gguf", "M.GGUF", "x.tar.gguf", ".gguf", "a.gguf.", "noext", ".hidden.gguf", "a.b.c", "..", "a..gguf")]

    return {
        "meta": {
            "source_sha256": {s: hashlib.sha256((REPO / s).read_bytes()).hexdigest() for s in SOURCES},
            "python": sys.version.split()[0],
        },
        "registry": ModelRegistry.get_supported_archs(),
        "fixtures": fx.entries,
        "probe": probe_cases,
        "tree": tree_cases,
        "path": path_cases,
        "suffix": suffix_cases,
        "join": join_cases,
        "parts": part_cases,
    }


def main() -> None:
    fx = Fixtures()
    try:
        doc = build(fx)
    finally:
        shutil.rmtree(fx.root, ignore_errors=True)
    assert sys.modules["torch"] is _torch, "只能用桩 torch"
    text = json.dumps(doc, ensure_ascii=False, indent=1) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(REPO)}  ({len(text.encode('utf-8'))} bytes, "
          f"sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]})  "
          f"probe={len(doc['probe'])} tree={len(doc['tree'])} path={len(doc['path'])} suffix={len(doc['suffix'])}")


if __name__ == "__main__":
    main()
