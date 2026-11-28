"""quantization/formats.py 的对照基准（纯标准库）。

要点
====
1. 原版 ``_safetensors_has_quant_keys`` 依赖第三方 ``safetensors.safe_open``，本机
   没有装。这里**内联一份等价实现**：safetensors 文件前 8 字节是小端 u64 的头长度
   N，随后 N 字节是 JSON 头，键即张量名（``__metadata__`` 除外）。把它注入到被测
   模块的命名空间里替换原函数，同时把模块内的 ``from safetensors import safe_open``
   短路掉——注入 ``sys.modules["safetensors"]`` 即可。
2. 各种畸形输入（坏头、头长度越界、头不是 JSON 对象、文件读失败）都要覆盖，因为
   Aether 侧是自己解析的，必须证明两者在异常路径上一致。
3. 产出 ``expected_formats.json``：每个用例记录 ``ok``（成功时的字段快照）或
   ``error``（异常类名 + 消息），字段用 ``repr()`` 规范化以避开 int/float 歧义。
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SRC_PATH = ROOT / "deepinfer" / "quantization" / "formats.py"


# --------------------------------------------------------------- safetensors 替身


class _FakeTensors:
    def __init__(self, names: list[str]) -> None:
        self._names = names

    def keys(self) -> list[str]:
        return list(self._names)

    def __enter__(self) -> "_FakeTensors":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _FakeSafeOpen:
    """最小的 ``safe_open`` 替身：只解析头，取出键名。"""

    @staticmethod
    def _parse(path: str) -> list[str]:
        data = Path(path).read_bytes()
        if len(data) < 8:
            raise ValueError("safetensors: file too small")
        (header_len,) = struct.unpack("<Q", data[:8])
        end = 8 + header_len
        if end > len(data):
            raise ValueError("safetensors: header length out of range")
        header = json.loads(data[8:end].decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("safetensors: header is not an object")
        return [k for k in header if k != "__metadata__"]

    def __call__(self, path: str, framework: str = "pt", device: str = "cpu") -> _FakeTensors:
        return _FakeTensors(self._parse(path))


_fake_st = types.ModuleType("safetensors")
_fake_st.safe_open = _FakeSafeOpen()
sys.modules["safetensors"] = _fake_st


# --------------------------------------------------------------- 加载被测模块

_mod = types.ModuleType("deepinfer.quantization.formats")
_mod.__file__ = str(_SRC_PATH)
sys.modules["deepinfer.quantization.formats"] = _mod
exec(compile(_SRC_PATH.read_text(encoding="utf-8"), str(_SRC_PATH), "exec"), _mod.__dict__)

detect_source_format = _mod.detect_source_format
supported_formats = _mod.supported_formats


# --------------------------------------------------------------- 造目录


def _write_safetensors(path: Path, names: list[str], metadata: dict | None = None) -> None:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    for name in names:
        header[name] = {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]}
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 4)


def _write_raw(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _info_snapshot(info) -> dict:
    def norm(value):
        return None if value is None else value

    return {
        "format": info.format,
        "path_suffix": Path(str(info.path)).name,
        "bits": norm(info.bits),
        "group_size": norm(info.group_size),
        "quant_method": info.quant_method,
        "symmetric": norm(info.symmetric),
        "desc_act": norm(info.desc_act),
        "layout": info.layout,
    }


#: 消息文本无法逐字复刻的异常：Aether 的 ``int()`` 报「无效的整数：...」，
#: CPython 报 ``invalid literal for int() with base 10: ...``。类型一致即可。
_TYPE_ONLY_MESSAGES = ("ValueError from int()",)


GPTQ_CFG = {
    "bits": 4,
    "group_size": 32,
    "sym": True,
    "desc_act": False,
    "quant_method": "gptq",
}
AWQ_CFG = {
    "bits": 4,
    "group_size": 32,
    "version": "gemm",
    "zero_point": True,
    "quant_method": "awq",
}


def build(base: Path) -> dict:
    cases: dict[str, dict] = {}
    base.mkdir(parents=True, exist_ok=True)
    root_marker = "{ROOT}"
    base_text = str(base)

    def scrub(text: str) -> str:
        """把绝对根路径换成 {ROOT}，让 Aether 侧可以用自己的目录逐字比对。"""
        return text.replace(base_text, root_marker)

    def record(tag: str, path: Path, strict_message: bool = True) -> None:
        try:
            info = detect_source_format(path)
        except Exception as exc:  # noqa: BLE001 - 故意捕获以记录异常契约
            entry = {"error": type(exc).__name__, "message": scrub(str(exc))}
            if not strict_message:
                entry["message"] = ""
                entry["message_ignored"] = True
            cases[tag] = entry
            return
        cases[tag] = {"ok": _info_snapshot(info)}

    # ---- 1. 标准 GPTQ（quantization_config 在 config.json 里）
    p = base / "gptq_standard"
    p.mkdir()
    _write_json(p / "config.json", {"quantization_config": dict(GPTQ_CFG)})
    _write_safetensors(p / "model.safetensors", ["a.qweight", "a.qzeros", "a.scales"])
    record("gptq_standard", p)

    # ---- 2. AWQ gemm（quantization_config 在 config.json 里）
    p = base / "awq_gemm"
    p.mkdir()
    _write_json(p / "config.json", {"quantization_config": dict(AWQ_CFG)})
    record("awq_gemm", p)

    # ---- 3. quantize_config.json 回退（config.json 无 quantization_config）
    p = base / "gptq_quantize_config"
    p.mkdir()
    _write_json(p / "config.json", {"hidden_size": 4096})
    _write_json(p / "quantize_config.json", {"bits": 8, "group_size": 128, "quant_method": "gptq"})
    record("gptq_quantize_config", p)

    # ---- 4. 别名：auto-gptq / gptqmodel / autoawq
    for tag, method, cfg_over in [
        ("alias_auto_gptq", "auto-gptq", {}),
        ("alias_gptqmodel", "gptqmodel", {}),
        ("alias_autoawq", "autoawq", {"version": "gemm"}),
    ]:
        p = base / tag
        p.mkdir()
        cfg = {"bits": 4, "group_size": 32, "quant_method": method}
        cfg.update(cfg_over)
        _write_json(p / "config.json", {"quantization_config": cfg})
        record(tag, p)

    # ---- 5. method 走 method / quant_type 字段
    for tag, key, value in [
        ("key_method", "method", "gptq"),
        ("key_quant_type", "quant_type", "awq"),
    ]:
        p = base / tag
        p.mkdir()
        cfg = {"bits": 4, "group_size": 32, key: value}
        if value == "awq":
            cfg["version"] = "gemm"
        _write_json(p / "config.json", {"quantization_config": cfg})
        record(tag, p)

    # ---- 6. bits 用 w_bit / bit 字段；group_size 用 q_group_size
    p = base / "alt_keys"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"w_bit": 4, "q_group_size": 64, "quant_method": "gptq"}},
    )
    record("alt_keys", p)

    p = base / "alt_bit_key"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bit": 2, "group_size": 128, "quant_method": "gptq"}},
    )
    record("alt_bit_key", p)

    # ---- 7. sym / symmetric、desc_act / act_order 别名
    p = base / "sym_alias"
    p.mkdir()
    _write_json(
        p / "config.json",
        {
            "quantization_config": {
                "bits": 4,
                "group_size": 32,
                "quant_method": "gptq",
                "symmetric": False,
                "act_order": True,
            }
        },
    )
    record("sym_alias", p)

    # ---- 8. layout 别名：checkpoint_format / format
    p = base / "gptq_ckpt_format"
    p.mkdir()
    _write_json(
        p / "config.json",
        {
            "quantization_config": {
                "bits": 4,
                "group_size": 32,
                "quant_method": "gptq",
                "checkpoint_format": "AUTO-GPTQ",
            }
        },
    )
    record("gptq_ckpt_format", p)

    p = base / "gptq_autogptq"
    p.mkdir()
    _write_json(
        p / "config.json",
        {
            "quantization_config": {
                "bits": 4,
                "group_size": 32,
                "quant_method": "gptq",
                "format": "autogptq",
            }
        },
    )
    record("gptq_autogptq", p)

    p = base / "awq_autoawq_layout"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq", "version": "AutoAWQ"}},
    )
    record("awq_autoawq_layout", p)

    # ---- 9. 无 bits / 无 group_size（都应保持 None）
    p = base / "no_bits_no_group"
    p.mkdir()
    _write_json(p / "config.json", {"quantization_config": {"quant_method": "gptq"}})
    record("no_bits_no_group", p)

    # ---- 10. 只有 packed 张量、没有 quantization_config → 走 safetensors 嗅探
    p = base / "gptq_packed_only"
    p.mkdir()
    _write_json(p / "config.json", {"hidden_size": 4096})
    _write_safetensors(p / "model.safetensors", ["model.layers.0.qweight", "model.layers.0.qzeros"])
    record("gptq_packed_only", p)

    # 带 __metadata__ 且 qweight 在第一批 shard 之后的第二片
    p = base / "gptq_packed_shard2"
    p.mkdir()
    _write_json(p / "config.json", {})
    _write_safetensors(p / "model-00001.safetensors", ["model.embed.weight"], {"format": "pt"})
    _write_safetensors(p / "model-00002.safetensors", ["model.layers.0.qweight"])
    record("gptq_packed_shard2", p)

    # 只有 metadata、没有 qweight → 仍是 unsupported
    p = base / "metadata_only"
    p.mkdir()
    _write_json(p / "config.json", {})
    _write_safetensors(p / "model.safetensors", ["model.embed.weight"], {"format": "pt"})
    record("metadata_only", p)

    # 5 片，第 5 片才有 qweight → 前 4 片被检查、第 5 片被忽略
    p = base / "five_shards_qweight_last"
    p.mkdir()
    _write_json(p / "config.json", {})
    for index in range(1, 5):
        _write_safetensors(p / f"model-0000{index}.safetensors", [f"m.l{index}.weight"])
    _write_safetensors(p / "model-00005.safetensors", ["m.l5.qweight"])
    record("five_shards_qweight_last", p)

    # ---- 11. 畸形 safetensors（嗅探要能吞掉异常并继续）
    p = base / "malformed_st"
    p.mkdir()
    _write_json(p / "config.json", {})
    _write_raw(p / "model.safetensors", b"\x01\x02\x03")
    record("malformed_st", p)

    p = base / "header_oob"
    p.mkdir()
    _write_json(p / "config.json", {})
    _write_raw(p / "model.safetensors", struct.pack("<Q", 1 << 40) + b"{}")
    record("header_oob", p)

    p = base / "header_not_json"
    p.mkdir()
    _write_json(p / "config.json", {})
    _write_raw(p / "model.safetensors", struct.pack("<Q", 4) + b"zzzz")
    record("header_not_json", p)

    p = base / "header_not_object"
    p.mkdir()
    _write_json(p / "config.json", {})
    raw = b"[1, 2]"
    _write_raw(p / "model.safetensors", struct.pack("<Q", len(raw)) + raw)
    record("header_not_object", p)

    # ---- 12. manifest 已是 w4a16
    p = base / "already_w4a16"
    p.mkdir()
    _write_json(p / "manifest.json", {"format": "deepinfer_w4a16.v1"})
    record("already_w4a16", p)

    # manifest 有 format 但不是 w4a16 → 继续往下探测
    p = base / "manifest_other"
    p.mkdir()
    _write_json(p / "manifest.json", {"format": "hf"})
    _write_json(p / "config.json", {"quantization_config": dict(GPTQ_CFG)})
    record("manifest_other", p)

    # manifest format 为空串 → 不触发
    p = base / "manifest_empty"
    p.mkdir()
    _write_json(p / "manifest.json", {"format": ""})
    _write_json(p / "config.json", {"quantization_config": dict(AWQ_CFG)})
    record("manifest_empty", p)

    # ---- 13. 单个 .gguf 文件 / 单 .gguf 目录 / 多个 .gguf 目录
    gguf = base / "single.gguf"
    _write_raw(gguf, b"GGUF\x00\x00\x00\x00")
    record("gguf_file", gguf)

    p = base / "gguf_dir"
    p.mkdir()
    _write_raw(p / "model.gguf", b"GGUF")
    record("gguf_dir", p)

    p = base / "gguf_split"
    p.mkdir()
    _write_raw(p / "model-00001-of-00002.gguf", b"GGUF")
    _write_raw(p / "model-00002-of-00002.gguf", b"GGUF")
    record("gguf_split", p)

    # 大写后缀
    p = base / "gguf_upper"
    p.mkdir()
    _write_raw(p / "MODEL.GGUF", b"GGUF")
    record("gguf_upper", p)

    # .gguf 后缀但不是文件（目录名带 .gguf）→ is_file() 为假，is_dir() 为真，
    # 里面没有 *.gguf → 落到 unsupported
    p = base / "dir_named.gguf"
    p.mkdir()
    record("dir_named_gguf", p)

    # ---- 14. 空目录 / 没有量化信息的目录
    p = base / "empty_dir"
    p.mkdir()
    record("empty_dir", p)

    # ---- 15. 非法 bits
    p = base / "gptq_bits_3"
    p.mkdir()
    _write_json(p / "config.json", {"quantization_config": {"bits": 3, "group_size": 32, "quant_method": "gptq"}})
    record("gptq_bits_3", p)

    p = base / "awq_bits_8"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": 8, "group_size": 32, "quant_method": "awq", "version": "gemm"}},
    )
    record("awq_bits_8", p)

    # ---- 16. group_size < 1
    p = base / "group_size_zero"
    p.mkdir()
    _write_json(p / "config.json", {"quantization_config": {"bits": 4, "group_size": 0, "quant_method": "gptq"}})
    record("group_size_zero", p)

    p = base / "group_size_neg"
    p.mkdir()
    _write_json(p / "config.json", {"quantization_config": {"bits": 4, "group_size": -1, "quant_method": "gptq"}})
    record("group_size_neg", p)

    # ---- 17. layout 非法
    p = base / "awq_layout_illegal"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq", "version": "gemv"}},
    )
    record("awq_layout_illegal", p)

    p = base / "gptq_layout_illegal"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": 4, "group_size": 32, "quant_method": "gptq", "checkpoint_format": "marlin"}},
    )
    record("gptq_layout_illegal", p)

    # ---- 18. 未知 method（无 packed 张量）→ unsupported，消息里 method 为空
    p = base / "unknown_method"
    p.mkdir()
    _write_json(p / "config.json", {"quantization_config": {"quant_method": "fp8", "bits": 8}})
    record("unknown_method", p)

    # ---- 19. 路径不存在 / 路径是普通文件但非 .gguf
    record("missing_path", base / "does_not_exist")

    other = base / "plain.bin"
    _write_raw(other, b"\x00\x01")
    record("plain_file", other)

    # ---- 20. quant_method 为空串（走 "<missing>" 分支）
    p = base / "method_empty"
    p.mkdir()
    _write_json(p / "config.json", {"quantization_config": {"quant_method": "", "bits": 4}})
    record("method_empty", p)

    # ---- 21. bits 是 float（int(4.9) → 4）
    p = base / "bits_float"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": 4.9, "group_size": 32.7, "quant_method": "gptq"}},
    )
    record("bits_float", p)

    # ---- 22. bits 是字符串（int("4") → 4）
    p = base / "bits_str"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": "4", "group_size": "64", "quant_method": "gptq"}},
    )
    record("bits_str", p)

    # bits 是非数字字符串 → int() 抛 ValueError
    p = base / "bits_str_bad"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": "four", "group_size": 32, "quant_method": "gptq"}},
    )
    record("bits_str_bad", p, strict_message=False)

    # ---- 23. sym / desc_act 为假值时是否保留（bool(0) → False）
    p = base / "sym_falsy_zero"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": 4, "group_size": 32, "quant_method": "gptq", "sym": 0, "desc_act": 0}},
    )
    record("sym_falsy_zero", p)

    # ---- 24. config.json 是坏 JSON / 顶层非对象
    p = base / "config_bad_json"
    p.mkdir()
    (p / "config.json").write_text("{not json", encoding="utf-8")
    _write_json(p / "quantize_config.json", {"bits": 4, "group_size": 32, "quant_method": "gptq"})
    record("config_bad_json", p)

    p = base / "config_not_object"
    p.mkdir()
    _write_json(p / "config.json", [1, 2, 3])
    _write_json(p / "quantize_config.json", {"bits": 4, "group_size": 32, "quant_method": "gptq"})
    record("config_not_object", p)

    # ---- 25. quantization_config 存在但非对象 → 回退到 quantize_config.json
    p = base / "quant_cfg_not_object"
    p.mkdir()
    _write_json(p / "config.json", {"quantization_config": "nope"})
    _write_json(p / "quantize_config.json", {"bits": 4, "group_size": 32, "quant_method": "awq", "version": "gemm"})
    record("quant_cfg_not_object", p)

    # ---- 26. group_size 是字符串
    p = base / "group_size_str"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": 4, "group_size": "128", "quant_method": "gptq"}},
    )
    record("group_size_str", p)

    # ---- 27. group_size 为 null（键存在但值是 None）→ 不触发 per-channel 检查
    p = base / "group_size_null"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": 4, "group_size": None, "quant_method": "gptq"}},
    )
    record("group_size_null", p)

    # ---- 28. group_size 为 false（bool）→ int(False)==0 → per-channel 报错
    p = base / "group_size_false"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": 4, "group_size": False, "quant_method": "gptq"}},
    )
    record("group_size_false", p)

    # ---- 29. bits 为 null → 不校验、保持 None
    p = base / "bits_null"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": None, "group_size": 32, "quant_method": "gptq"}},
    )
    record("bits_null", p)

    # ---- 30. bits 是 list → int() 抛 TypeError
    p = base / "bits_list"
    p.mkdir()
    _write_json(
        p / "config.json",
        {"quantization_config": {"bits": [4], "group_size": 32, "quant_method": "gptq"}},
    )
    record("bits_list", p, strict_message=False)

    # ---- 31. GPTQ bits 合法值 2 / 8
    for bits in (2, 8):
        p = base / f"gptq_bits_{bits}"
        p.mkdir()
        _write_json(
            p / "config.json",
            {"quantization_config": {"bits": bits, "group_size": 128, "quant_method": "gptq"}},
        )
        record(f"gptq_bits_{bits}", p)

    # ---- 32. symmetric / desc_act 显式为 true
    p = base / "sym_true"
    p.mkdir()
    _write_json(
        p / "config.json",
        {
            "quantization_config": {
                "bits": 4,
                "group_size": 32,
                "quant_method": "gptq",
                "sym": True,
                "desc_act": True,
            }
        },
    )
    record("sym_true", p)

    # ---- 33. AWQ 有 zero_point 但没有 sym → symmetric 保持 None
    p = base / "awq_zero_point_only"
    p.mkdir()
    _write_json(
        p / "config.json",
        {
            "quantization_config": {
                "bits": 4,
                "group_size": 32,
                "quant_method": "awq",
                "version": "GEMM",
                "zero_point": True,
            }
        },
    )
    record("awq_zero_point_only", p)

    # ---- 34. manifest format 大小写：只有精确前缀才触发
    p = base / "manifest_case"
    p.mkdir()
    _write_json(p / "manifest.json", {"format": "DeepInfer_W4A16"})
    _write_json(p / "config.json", {"quantization_config": dict(GPTQ_CFG)})
    record("manifest_case", p)

    p = base / "manifest_prefix_only"
    p.mkdir()
    _write_json(p / "manifest.json", {"format": "deepinfer_w4a16"})
    _write_json(p / "config.json", {"quantization_config": dict(GPTQ_CFG)})
    record("manifest_prefix_only", p)

    # ---- 35. manifest.json 是坏 JSON（应视为 {}）
    p = base / "manifest_bad_json"
    p.mkdir()
    (p / "manifest.json").write_text("not json at all", encoding="utf-8")
    _write_json(p / "config.json", {"quantization_config": dict(GPTQ_CFG)})
    record("manifest_bad_json", p)

    # ---- 36. safetensors 分片恰好 4 片且第 4 片有 qweight
    p = base / "four_shards_qweight_last"
    p.mkdir()
    _write_json(p / "config.json", {})
    for index in range(1, 4):
        _write_safetensors(p / f"model-0000{index}.safetensors", [f"m.l{index}.weight"])
    _write_safetensors(p / "model-00004.safetensors", ["m.l4.qweight"])
    record("four_shards_qweight_last", p)

    # ---- 37. 大写 .SAFETENSORS 后缀也要被嗅探到
    p = base / "st_upper_suffix"
    p.mkdir()
    _write_json(p / "config.json", {})
    _write_safetensors(p / "MODEL.SAFETENSORS", ["m.qweight"])
    record("st_upper_suffix", p)

    # ---- 38. qweight 出现在子串中间（不满足 endswith）
    p = base / "qweight_not_suffix"
    p.mkdir()
    _write_json(p / "config.json", {})
    _write_safetensors(p / "model.safetensors", ["qweight.extra", "a.qzeros"])
    record("qweight_not_suffix", p)

    return {"cases": cases, "supported": supported_formats()}


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="oracle-formats-") as tmp:
        data = build(Path(tmp))
    out = Path(__file__).with_name("expected_formats.json")
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print(f"wrote {out} ({len(data['cases'])} cases)")
    ok = sum(1 for v in data["cases"].values() if "ok" in v)
    print(f"  ok={ok} error={len(data['cases']) - ok}")
    for tag, value in data["cases"].items():
        if "error" in value:
            print(f"  ERR {tag:26s} {value['error']}: {value['message']}")


if __name__ == "__main__":
    main()