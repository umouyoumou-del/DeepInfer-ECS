"""gguf_index 的 oracle：用真实 numpy + 真实 gguf 生成 Aether 侧的对拍基准。

与 ``oracle_gguf_split.py`` 不同，这里**不能**用桩包：``gguf_index`` 的行为
本身就依赖 ``GGML_QUANT_SIZES``、``GGMLQuantizationType`` 与 ``dequantize``
的数值结果，桩掉 gguf 就等于把要验证的东西桩掉了。

好在 ``deepinfer/__init__.py`` 已经明确「严禁 import torch」，所以只要把
``PYTHONPATH`` 指到仓库根，``import deepinfer.moe.gguf_index`` 就能直接成功，
无需任何绕行。

产物 ``expected_gguf_index.json`` 覆盖四类基准：

1. ``sizes``    —— ``GGML_QUANT_SIZES`` 全表 + 每种类型的可反量化性探测。
                   Aether 侧的 ``gguf_table.ae`` 要逐条对上。
2. ``tensors``  —— 合成 GGUF 后由真实 ``GGUFIndex`` 解析出的 ``GGUFTensorInfo``
                   全字段（dims / numpy_shape / byte_shape / nbytes /
                   element_count / block_size / type_size / is_quantized /
                   qtype 数值与名字），以及 ``data_start`` / ``tensor_data_bytes``
                   / ``tensor_names`` / ``metadata``。
3. ``dequant``  —— 24 种可反量化格式 + F32/F16 的反量化结果，**以 float32
                   位模式的 hex 导出**。只有 hex 才能断言逐位相等；十进制
                   浮点会因解析误差把「差 1 ulp」误判成相等。
4. ``errors``   —— 校验链每条分支的错误类名与消息（魔法字/版本/对齐/秩/
                   块整除/截断/未知量化类型），以及 ``read_raw`` 的越界。
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # X:/DeepInfer-ECS
FIX = HERE / "_fixtures_gguf_index"
OUT = HERE / "expected_gguf_index.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gguf as gguf_pkg                                             # noqa: E402
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, dequantize  # noqa: E402
from gguf.quants import _type_traits                                # noqa: E402

from deepinfer.moe import gguf_index as gi                          # noqa: E402


# ------------------------------------------------------------------ 工具


def norm(path) -> str:
    return str(path).replace("\\", "/")


def f32_hex(value) -> str:
    """float32 位模式的十六进制串；NaN 也保持原始 payload。"""
    return struct.pack("<f", float(np.float32(value))).hex()


def f32_hex_array(array: np.ndarray) -> list[str]:
    flat = np.asarray(array, dtype=np.float32).reshape(-1)
    return [struct.pack("<f", float(v)).hex() for v in flat]


def record(call):
    """执行一个用例，返回「出错了」或「返回值」两种形状。"""
    try:
        return {"ok": call()}
    except BaseException as exc:                       # noqa: BLE001 - 就是要抓全部
        return {"error": type(exc).__name__, "message": str(exc)}


# ------------------------------------------------------- 合成 GGUF（同参考实现）


def write_string(buffer: bytearray, value: str) -> None:
    encoded = value.encode("utf-8")
    buffer.extend(struct.pack("<Q", len(encoded)))
    buffer.extend(encoded)


def write_gguf(path: Path, tensors, *, alignment: int = 32,
               version: int = 3, metadata=None) -> None:
    """把一个 GGUF 文件写到 ``path``。

    ``tensors`` 是 ``(name, dims, qtype_raw, raw_bytes)`` 的列表。
    ``metadata`` 是额外的 ``(key, type_id, payload_bytes)`` 三元组列表，
    用于覆盖元数据解析的各条分支。
    """
    header = bytearray(b"GGUF")
    entries = list(metadata or [])
    header.extend(struct.pack("<IQQ", version, len(tensors), 1 + len(entries)))
    write_string(header, "general.alignment")
    header.extend(struct.pack("<I", 4))
    header.extend(struct.pack("<I", alignment))
    for key, type_id, payload in entries:
        write_string(header, key)
        header.extend(struct.pack("<I", type_id))
        header.extend(payload)

    if alignment < 1:
        # 生成非法对齐样本时不能整除，直接用 1 做填充——反正尺寸校验在解析阶段
        pad = 1
    else:
        pad = alignment

    tensor_data = bytearray()
    offsets: list[int] = []
    for _name, _dims, _qtype, raw in tensors:
        offset = (len(tensor_data) + pad - 1) // pad * pad
        tensor_data.extend(b"\x00" * (offset - len(tensor_data)))
        offsets.append(offset)
        tensor_data.extend(raw)
    for (name, dims, qtype_raw, _raw), offset in zip(tensors, offsets, strict=True):
        write_string(header, name)
        header.extend(struct.pack("<I", len(dims)))
        for dim in dims:
            header.extend(struct.pack("<Q", dim))
        header.extend(struct.pack("<I", qtype_raw))
        header.extend(struct.pack("<Q", offset))
    data_start = (len(header) + pad - 1) // pad * pad
    header.extend(b"\x00" * (data_start - len(header)))
    path.write_bytes(bytes(header) + bytes(tensor_data))


# 每种格式的 scale 字段：(字节偏移, 字节宽度, 编码)。
# 块内 scale 的位置并不统一——Q4_0 在块首，Q6_K / TQ 系列在块尾，MXFP4 是单
# 字节 e8m0 指数，NVFP4 是 4 字节 ue4m3 共享指数。不按表写就会把随机字节当
# 成 f16 指数，产出 NaN / inf，基准就失去意义。
SCALE_SLOTS = {
    "Q4_0": [(0, 2, "f16")],
    "Q4_1": [(0, 2, "f16"), (2, 2, "f16")],
    "Q5_0": [(0, 2, "f16")],
    "Q5_1": [(0, 2, "f16"), (2, 2, "f16")],
    "Q8_0": [(0, 2, "f16")],
    "Q2_K": [(80, 2, "f16"), (82, 2, "f16")],
    "Q3_K": [(108, 2, "f16")],
    "Q4_K": [(0, 2, "f16"), (2, 2, "f16")],
    "Q5_K": [(0, 2, "f16"), (2, 2, "f16")],
    "Q6_K": [(208, 2, "f16")],
    "IQ2_XXS": [(0, 2, "f16")],
    "IQ2_XS": [(0, 2, "f16")],
    "IQ3_XXS": [(0, 2, "f16")],
    "IQ1_S": [(0, 2, "f16")],
    "IQ4_NL": [(0, 2, "f16")],
    "IQ3_S": [(0, 2, "f16")],
    "IQ2_S": [(0, 2, "f16")],
    "IQ4_XS": [(0, 2, "f16")],
    "IQ1_M": [],          # d 由 scales 的 4 个半字节拼出，没有独立 f16 字段
    "TQ1_0": [(52, 2, "f16")],
    "TQ2_0": [(64, 2, "f16")],
    "MXFP4": [(0, 1, "e8m0")],
    "NVFP4": [(0, 4, "ue4m3")],
}

# 正常档：各编码取「量级适中」的值，避免溢出把整块打成 inf
_NORMAL = {
    "f16": lambda rng: np.frombuffer(
        np.float16(2.0 ** int(rng.integers(-6, 6)) * 1.37).tobytes(), dtype=np.uint8),
    # x>=2 时 e8m0 解出 2**((x-1)-127)，取 121..133 约 2**-7..2**5
    "e8m0": lambda rng: np.array([int(rng.integers(121, 134))], dtype=np.uint8),
    # ue4m3 取 exp 6..8（约 0.5..3.0），4 个字节各一个
    "ue4m3": lambda rng: rng.integers(0x30, 0x41, size=4, dtype=np.uint8),
}

# 边缘档：每种编码四个极端 scale，用于验证标量因子饱和 / 退化路径
_EDGE = {
    "f16": [
        b"\x00\x00",              # +0
        b"\x00\x04",              # 最小正规格化 2**-14
        b"\xff\x7b",              # 最大 65504
        b"\x01\x00",              # 最小非规格化 2**-24
    ],
    # x>=2 时 e8m0 解出 2**((x-1)-127)：0x01 -> 2**-126（最小规格化），
    # 0x02 -> 1.0，0x7e -> 2**125，0x7f -> 2**126。只留 0x7f 一档会乘出 inf，
    # 既覆盖饱和路径，又不至于让整批基准退化成一堆 inf。
    "e8m0": [b"\x01", b"\x02", b"\x7e", b"\x7f"],
    "ue4m3": [b"\x00" * 4, b"\x7f" * 4, b"\x08" * 4, b"\x78" * 4],
}


def rand_blocks(qtype: GGMLQuantizationType, n_blocks: int, seed: int) -> np.ndarray:
    """生成 ``(n_blocks, type_size)`` 的随机原始字节。

    scale 字段按 ``SCALE_SLOTS`` 写成可控值，其余字节全随机——随机字节足以覆盖
    IQ / TQ 系列的全部索引路径与符号位组合。scale 逐块扰动：TQ 系列的值域本身
    只有 {-1,0,1,2}，若各块 scale 相同，整批输出会被压缩成 5 个不同值，基准就
    测不出标量因子乘错这类偏差。
    """
    rng = np.random.default_rng(seed)
    _block_size, type_size = GGML_QUANT_SIZES[qtype]
    raw = rng.integers(0, 256, size=(n_blocks, type_size), dtype=np.uint8)
    slots = SCALE_SLOTS.get(qtype.name, ())
    for block in range(n_blocks):
        for offset, width, kind in slots:
            raw[block, offset:offset + width] = _NORMAL[kind](rng)
    return raw


def apply_edge_scale(raw: np.ndarray, qtype: GGMLQuantizationType, variant: int) -> None:
    """把最后一整块覆盖成第 ``variant`` 档极端 scale（就地修改）。"""
    for offset, width, kind in SCALE_SLOTS.get(qtype.name, ()):
        raw[-1, offset:offset + width] = np.frombuffer(
            _EDGE[kind][variant], dtype=np.uint8)


# ---------------------------------------------------------------- 1. sizes


def build_sizes() -> dict:
    """``GGML_QUANT_SIZES`` 全表 + 每种的 dequantize 支持情况。"""
    table = {}
    for qtype, (block_size, type_size) in GGML_QUANT_SIZES.items():
        trait = _type_traits.get(qtype)
        has_impl = trait is not None and hasattr(trait, "dequantize_blocks")
        table[str(int(qtype))] = {
            "name": qtype.name,
            "value": int(qtype),
            "block_size": int(block_size),
            "type_size": int(type_size),
            "dequantizable": bool(has_impl),
            # 非 IQ 系列没有 grid_hex，__Quant 的基类占位值是 (0, 0)，
            # 直接取会误导出「有 0×0 网格」，这里显式归一成 null。
            "grid_shape": None if trait is None or not hasattr(trait, "grid_hex")
                          else list(trait.grid_shape),
            "grid_delta": None if trait is None or getattr(trait, "delta", None) is None
                          else float(trait.delta),
        }
    return {
        "table": table,
        "count": len(table),
        "dequantizable_names": sorted(
            name for name, row in table.items() if row["dequantizable"]
        ),
        "gguf_version": _gguf_version(),
        "numpy_version": np.__version__,
    }


def _gguf_version() -> str:
    from importlib.metadata import version
    return version("gguf")


# -------------------------------------------------------- 2. tensors（表头）


# 覆盖：非量化、量化、1 维 / 2 维 / 3 维、多张量、block-size 边界
TENSOR_SPECS = {
    "f32_2d": [
        ("test.weight", (4, 2), GGMLQuantizationType.F32, 8),
    ],
    "f16_1d": [
        ("test.bias", (6,), GGMLQuantizationType.F16, 6),
    ],
    "bf16_2d": [
        ("test.scale", (4, 4), GGMLQuantizationType.BF16, 16),
    ],
    "q4_0_2d": [
        ("blk.0.attn_q.weight", (64, 2), GGMLQuantizationType.Q4_0, None),
    ],
    "q4_k_3d_experts": [
        ("blk.1.ffn_gate_exps.weight", (256, 2, 3), GGMLQuantizationType.Q4_K, None),
    ],
    "q4_k_rank3_swapped": [
        # 反转后末维正好是 QK_K，覆盖「末维需要量化换算」的路径
        ("blk.2.ffn_down_exps.weight", (256, 4, 2), GGMLQuantizationType.Q4_K, None),
    ],
    "multi_mixed": [
        ("a.f32", (8, 2), GGMLQuantizationType.F32, 16),
        ("b.q8_0", (32, 3), GGMLQuantizationType.Q8_0, None),
        ("c.q6_k", (256, 1), GGMLQuantizationType.Q6_K, None),
        ("d.f16", (4,), GGMLQuantizationType.F16, 4),
    ],
    "iq3_s_2d": [
        ("x.iq3_s", (512, 2), GGMLQuantizationType.IQ3_S, None),
    ],
}


def build_tensors() -> dict:
    """解析每份合成 GGUF，导出全部可观察字段。"""
    result = {}
    for tag, spec in TENSOR_SPECS.items():
        path = FIX / f"{tag}.gguf"
        prepared = []
        for name, dims, qtype, raw_len in spec:
            block_size, type_size = GGML_QUANT_SIZES[qtype]
            elements = math.prod(dims)
            blocks = elements // block_size
            nbytes = blocks * type_size
            # byte_shape 只在 oracle 侧做交叉校验用（权威值从 index.tensor() 取）
            rev = tuple(reversed(dims))
            byte_shape = (*rev[:-1], rev[-1] // block_size * type_size)
            if math.prod(byte_shape) != nbytes:
                raise AssertionError(
                    f"{tag}/{name}: byte_shape {byte_shape} != nbytes {nbytes}")
            if qtype in (GGMLQuantizationType.F32, GGMLQuantizationType.F16,
                         GGMLQuantizationType.BF16):
                raw = bytes(range(nbytes % 256)) * (nbytes // 256) + bytes(range(nbytes % 256))
                raw = (b"\x01\x02\x03\x04" * (nbytes // 4 + 1))[:nbytes]
            else:
                raw = rand_blocks(qtype, blocks, 5).tobytes()
            prepared.append((name, dims, int(qtype), raw))

        write_gguf(path, prepared)
        index = gi.GGUFIndex(path)
        entry = {
            "path": norm(path),
            "version": index.version,
            "alignment": index.alignment,
            "data_start": index.data_start,
            "file_size": index.file_size,
            "tensor_data_bytes": index.tensor_data_bytes,
            "tensor_names": index.tensor_names(),
            "tensor_names_prefix": {
                "blk.": index.tensor_names("blk."),
                "a": index.tensor_names("a"),
                "zz": index.tensor_names("zz"),
            },
            "metadata": {k: _plain(v) for k, v in index.metadata.items()},
            "tensors": {},
        }
        for name, dims, qtype, raw in prepared:
            info = index.tensor(name)
            entry["tensors"][name] = {
                "name": info.name,
                "dims": list(info.dims),
                "qtype_value": int(info.qtype),
                "qtype_name": info.qtype.name,
                "offset": info.offset,
                "nbytes": info.nbytes,
                "element_count": info.element_count,
                "block_size": info.block_size,
                "type_size": info.type_size,
                "is_quantized": info.is_quantized,
                "byte_shape": _safe(lambda: list(info.byte_shape)),
                "numpy_shape": list(info.numpy_shape),
            }
            # raw 读取（整段 + 相对偏移切片 + copy）都必须是同一批字节
            whole = index.read_raw(info)
            sliced = index.read_raw(info, relative_offset=0, count=min(4, info.nbytes))
            entry["tensors"][name]["raw_whole"] = f32_hex_array(whole.astype(np.float32))[:0]
            entry["tensors"][name]["raw_whole_u8"] = [int(x) for x in whole]
            entry["tensors"][name]["raw_head_u8"] = [int(x) for x in sliced]
            entry["tensors"][name]["raw_tail_u8"] = [
                int(x) for x in index.read_raw(
                    info, relative_offset=max(0, info.nbytes - 4),
                    count=min(4, info.nbytes))
            ]
            entry["tensors"][name]["tensor_by_string"] = index.tensor(name).nbytes
        # 不量化时 byte_shape 应报错
        index.close()
        result[tag] = entry
    return result


def _safe(call):
    try:
        return call()
    except BaseException as exc:                        # noqa: BLE001
        return {"error": type(exc).__name__, "message": str(exc)}


def _plain(value):
    """把元数据值转成 JSON 可表达的形式。"""
    if isinstance(value, (bytes, bytearray)):
        return {"bytes_hex": bytes(value).hex()}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return {"float_hex": f32_hex(value)}
    return value


# ------------------------------------------------------------ 3. dequant


DEQUANT_SPECS = {
    # 每种格式的 dims；块数由 dims 与 block_size 推出，保证字节数与张量声明一致。
    # 各形状都至少跨 2 块，能覆盖 visitor 的多块路径。
    "F32": (64,),
    "F16": (64,),
    "BF16": (64,),
    "Q4_0": (64,),
    "Q4_1": (64,),
    "Q5_0": (64,),
    "Q5_1": (64,),
    "Q8_0": (64,),
    "Q2_K": (256, 2),
    "Q3_K": (256, 2),
    "Q4_K": (256, 2),
    "Q5_K": (256, 2),
    "Q6_K": (256, 2),
    "IQ2_XXS": (256, 2),
    "IQ2_XS": (256, 2),
    "IQ3_XXS": (256, 2),
    "IQ1_S": (256, 2),
    "IQ4_NL": (64,),
    "IQ3_S": (256, 2),
    "IQ2_S": (256, 2),
    "IQ4_XS": (256, 2),
    "IQ1_M": (256, 2),
    "TQ1_0": (256, 2),
    "TQ2_0": (256, 2),
    "MXFP4": (64,),
    "NVFP4": (128, 2),
}

DEQUANT_SEEDS = (17, 23, 91, 131)

_VIEW_TYPES = (
    GGMLQuantizationType.F32,
    GGMLQuantizationType.F16,
    GGMLQuantizationType.BF16,
)


def build_dequant() -> dict:
    """24 种量化 + F32/F16，以 float32 位模式 hex 导出（多组种子）。"""
    result = {}
    for spec_name, dims in DEQUANT_SPECS.items():
        qtype = GGMLQuantizationType[spec_name]
        block_size, type_size = GGML_QUANT_SIZES[qtype]
        elements = math.prod(dims)
        n_blocks = elements // block_size
        if elements % block_size:
            raise AssertionError(f"{spec_name}: {elements} 不是 {block_size} 的整数倍")
        cases = []
        for seed in DEQUANT_SEEDS:
            raw = rand_blocks(qtype, n_blocks, seed)
            # 最后一块覆盖成极端 scale（0 / 最小规格化 / 最大 / 最小非规格化）
            if qtype not in _VIEW_TYPES:
                apply_edge_scale(raw, qtype, seed % 4)
            data = raw.reshape(-1)
            path = FIX / f"dq_{spec_name}_{seed}.gguf"
            write_gguf(path, [("w", dims, int(qtype), raw.tobytes())])
            index = gi.GGUFIndex(path)
            info = index.tensor("w")
            # BF16 属于可反量化类型，但 read_tensor 的 view 分支只认 F32/F16，
            # 真实实现会抛 NotImplementedError —— 这是需要复刻的行为，记成错误分支。
            outcome = record(lambda: f32_hex_array(index.read_tensor("w")))
            # 同时给出 gguf.dequantize 的直调结果：BF16 在 read_tensor 里被拒，
            # 但 dequantize() 自己能处理，Aether 侧的 bf16 解码要拿这条对拍。
            # reshape 形状必须凑成「末轴正好是一个元素宽」：量化格式按 byte_shape
            # 摊开；F32/F16/BF16 则是 (-1, type_size)，让 dequantize 的 view 能成立。
            if info.is_quantized:
                fit_shape = info.byte_shape
            else:
                fit_shape = (-1, type_size)
            direct = record(lambda: f32_hex_array(
                dequantize(raw.reshape(fit_shape), qtype)))
            entry = {
                "seed": seed,
                "qtype_value": int(qtype),
                "qtype_name": qtype.name,
                "block_size": block_size,
                "type_size": type_size,
                "byte_shape": _safe(lambda: list(info.byte_shape)),
                "numpy_shape": list(info.numpy_shape),
                "nbytes": info.nbytes,
                "raw_u8": [int(x) for x in data],
                "read_tensor": _normed(outcome),
                "dequantize_direct": _normed(direct),
                "is_quantized": info.is_quantized,
            }
            index.close()
            cases.append(entry)
        result[spec_name] = cases
    return result


# ------------------------------------------------------------- 4. errors


def build_errors() -> dict:
    """校验链每条分支。消息里的路径统一换成 '/' 以便两侧逐字比对。"""
    good_q4_k = rand_blocks(GGMLQuantizationType.Q4_K, 2, 3).tobytes()
    cases = {}

    def one(tag, path, *, use_mmap=False, opener=None):
        def run():
            index = (opener or gi.GGUFIndex)(path, use_mmap=use_mmap)
            try:
                return {
                    "version": index.version,
                    "data_start": index.data_start,
                    "tensor_names": index.tensor_names(),
                }
            finally:
                index.close()
        cases[tag] = _normed(record(run))

    # 正常文件，use_mmap=True / False 结果应一致
    ok_path = FIX / "ok.gguf"
    write_gguf(ok_path, [("w", (256, 2), int(GGMLQuantizationType.Q4_K), good_q4_k)])
    one("ok_mmap", ok_path, use_mmap=True)
    one("ok_nommap", ok_path, use_mmap=False)

    # 魔法字错误
    bad_magic = FIX / "bad_magic.gguf"
    bad_magic.write_bytes(b"GGML" + ok_path.read_bytes()[4:])
    one("bad_magic", bad_magic)

    # 版本不支持（1 / 0 / 4）
    for ver in (0, 1, 4, 99):
        p = FIX / f"ver_{ver}.gguf"
        body = bytearray(ok_path.read_bytes())
        body[4:8] = struct.pack("<I", ver)
        p.write_bytes(bytes(body))
        one(f"bad_version_{ver}", p)

    # 对齐非法（0 / 3 / -1 / 非 2 的幂）
    for align in (0, 3, 6, 100):
        p = FIX / f"align_{align}.gguf"
        write_gguf(p, [("w", (256, 2), int(GGMLQuantizationType.Q4_K), good_q4_k)],
                   alignment=align)
        one(f"bad_align_{align}", p)

    # 秩非法（0 / 9）
    for rank in (0, 9):
        p = FIX / f"rank_{rank}.gguf"
        write_gguf(p, [("w", tuple([1] * rank) or (), int(GGMLQuantizationType.F32),
                        b"\x00\x00\x00\x00" * max(1, rank))])
        one(f"bad_rank_{rank}", p)

    # 元素数不是块大小整数倍
    p = FIX / "not_multiple.gguf"
    write_gguf(p, [("w", (100,), int(GGMLQuantizationType.Q4_0),
                    rand_blocks(GGMLQuantizationType.Q4_0, 3, 1).tobytes())])
    one("not_multiple", p)

    # 未知量化类型（5 与 999）
    for bad_type in (5, 999):
        p = FIX / f"qtype_{bad_type}.gguf"
        write_gguf(p, [("w", (4,), bad_type, b"\x00" * 64)])
        one(f"bad_qtype_{bad_type}", p)

    # 截断：砍掉最后一截
    for cut in (1, 16, 64, 4096):
        p = FIX / f"trunc_{cut}.gguf"
        p.write_bytes(ok_path.read_bytes()[:-cut] if cut < ok_path.stat().st_size
                      else b"GGUF")
        one(f"truncated_{cut}", p)

    # 文件不存在
    one("missing_file", FIX / "no_such_file.gguf")

    # 元数据：标量各类型 + 数组（小数组完整解析 / 大数组跳过）
    meta_path = FIX / "metadata.gguf"
    blob = bytearray()
    write_string(blob, "meta.u8"); blob.extend(struct.pack("<I", 0)); blob.extend(struct.pack("<B", 200))
    write_string(blob, "meta.i8"); blob.extend(struct.pack("<I", 1)); blob.extend(struct.pack("<b", -5))
    write_string(blob, "meta.u16"); blob.extend(struct.pack("<I", 2)); blob.extend(struct.pack("<H", 65535))
    write_string(blob, "meta.i16"); blob.extend(struct.pack("<I", 3)); blob.extend(struct.pack("<h", -32768))
    write_string(blob, "meta.u32"); blob.extend(struct.pack("<I", 4)); blob.extend(struct.pack("<I", 4294967295))
    write_string(blob, "meta.i32"); blob.extend(struct.pack("<I", 5)); blob.extend(struct.pack("<i", -2147483648))
    write_string(blob, "meta.f32"); blob.extend(struct.pack("<I", 6)); blob.extend(struct.pack("<f", 1.5))
    write_string(blob, "meta.bool"); blob.extend(struct.pack("<I", 7)); blob.extend(struct.pack("<?", True))
    write_string(blob, "meta.str"); blob.extend(struct.pack("<I", 8)); write_string(blob, "hello 世界")
    write_string(blob, "meta.u64"); blob.extend(struct.pack("<I", 10)); blob.extend(struct.pack("<Q", 2**63))
    write_string(blob, "meta.i64"); blob.extend(struct.pack("<I", 11)); blob.extend(struct.pack("<q", -2**63))
    write_string(blob, "meta.f64"); blob.extend(struct.pack("<I", 12)); blob.extend(struct.pack("<d", 2.5))
    # 小数组（3 个 u32）
    write_string(blob, "meta.arr_u32"); blob.extend(struct.pack("<I", 9))
    blob.extend(struct.pack("<I", 4)); blob.extend(struct.pack("<Q", 3))
    blob.extend(struct.pack("<III", 7, 8, 9))
    # 小数组（3 个 string）
    write_string(blob, "meta.arr_str"); blob.extend(struct.pack("<I", 9))
    blob.extend(struct.pack("<I", 8)); blob.extend(struct.pack("<Q", 2))
    write_string(blob, "ab"); write_string(blob, "cd")
    # 大数组（40 个 u8，> max_array=32，应被跳过并给出摘要）
    write_string(blob, "meta.arr_big"); blob.extend(struct.pack("<I", 9))
    blob.extend(struct.pack("<I", 0)); blob.extend(struct.pack("<Q", 40))
    blob.extend(bytes(range(40)))
    # 嵌套数组（2 个数组，各 2 个 i16）
    write_string(blob, "meta.arr_nested"); blob.extend(struct.pack("<I", 9))
    blob.extend(struct.pack("<I", 9)); blob.extend(struct.pack("<Q", 2))
    for _ in range(2):
        blob.extend(struct.pack("<I", 3)); blob.extend(struct.pack("<Q", 2))
        blob.extend(struct.pack("<hh", -1, 1))
    # 未知元数据类型 99 单独一个文件：它会中止整份解析，混在 valid 文件里会把
    # 前面 16 条正常条目全部作废。
    p = FIX / "meta_unknown_type.gguf"
    h = bytearray(b"GGUF")
    h.extend(struct.pack("<IQQ", 3, 0, 2))
    write_string(h, "general.alignment")
    h.extend(struct.pack("<I", 4))
    h.extend(struct.pack("<I", 32))
    write_string(h, "meta.unknown")
    h.extend(struct.pack("<I", 99))
    h.extend(b"\x00" * 8)
    p.write_bytes(bytes(h))
    cases["bad_metadata_type"] = _normed(record(lambda: gi.GGUFIndex(p).version))

    # 元数据文件：只放合法条目
    meta_count = 16
    header = bytearray(b"GGUF")
    header.extend(struct.pack("<IQQ", 3, 0, meta_count))
    header.extend(blob)
    data_start = (len(header) + 32 - 1) // 32 * 32
    header.extend(b"\x00" * (data_start - len(header)))
    meta_path.write_bytes(bytes(header))

    probe = _normed(record(lambda: _metadata_probe(meta_path)))
    got = probe.get("ok", {}).get("metadata", {})
    if len(got) != meta_count:
        raise AssertionError(
            f"元数据条数不符：声明 {meta_count}，解析出 {len(got)}：{sorted(got)}")
    cases["metadata_ok"] = probe

    # 未知元素类型的数组
    p = FIX / "meta_bad_elem.gguf"
    h = bytearray(b"GGUF")
    h.extend(struct.pack("<IQQ", 3, 0, 1))
    write_string(h, "bad")
    h.extend(struct.pack("<I", 9))
    h.extend(struct.pack("<I", 77))          # 未知元素类型
    h.extend(struct.pack("<Q", 40))          # 超过 max_array，走 skip 分支
    h.extend(b"\x00" * 32)
    p.write_bytes(bytes(h))
    cases["bad_array_element_type"] = _normed(record(lambda: gi.GGUFIndex(p).version))

    # 未知元素类型但数组很小，走 metadata_value 递归而不是 skip 分支
    p = FIX / "meta_bad_elem_small.gguf"
    h = bytearray(b"GGUF")
    h.extend(struct.pack("<IQQ", 3, 0, 1))
    write_string(h, "bad")
    h.extend(struct.pack("<I", 9))
    h.extend(struct.pack("<I", 77))          # 未知元素类型
    h.extend(struct.pack("<Q", 2))           # <= max_array
    h.extend(b"\x00" * 32)
    p.write_bytes(bytes(h))
    cases["bad_array_element_small"] = _normed(
        record(lambda: gi.GGUFIndex(p).version))

    # 未知标量类型
    p = FIX / "meta_bad_scalar.gguf"
    h = bytearray(b"GGUF")
    h.extend(struct.pack("<IQQ", 3, 0, 1))
    write_string(h, "bad")
    h.extend(struct.pack("<I", 88))
    h.extend(b"\x00" * 16)
    p.write_bytes(bytes(h))
    cases["bad_scalar_type"] = _normed(record(lambda: gi.GGUFIndex(p).version))

    # read_raw 越界 / 负偏移
    def raw_bounds():
        index = gi.GGUFIndex(ok_path, use_mmap=False)
        info = index.tensor("w")
        out = {}
        for tag, kw in {
            "neg_offset": dict(relative_offset=-1),
            "neg_count": dict(count=-1),
            "past_end": dict(relative_offset=0, count=info.nbytes + 1),
            "offset_past": dict(relative_offset=info.nbytes + 1),
        }.items():
            out[tag] = _normed(record(lambda kw=kw: int(index.read_raw(info, **kw)[0])))
        out["missing_tensor"] = _normed(record(lambda: index.tensor("nope").nbytes))
        index.close()
        return out
    cases["read_raw_bounds"] = _normed(record(raw_bounds))

    # expert_tensor 的各类拒绝路径
    def expert_paths():
        p = FIX / "experts.gguf"
        raw = rand_blocks(GGMLQuantizationType.Q4_K, 6, 4)
        write_gguf(p, [("e", (256, 2, 3), int(GGMLQuantizationType.Q4_K), raw.tobytes())])
        p2 = FIX / "not3d.gguf"
        write_gguf(p2, [("e", (256, 2), int(GGMLQuantizationType.Q4_K),
                        rand_blocks(GGMLQuantizationType.Q4_K, 2, 4).tobytes())])
        index = gi.GGUFIndex(p)
        index2 = gi.GGUFIndex(p2)
        out = {}
        out["ok_expert1"] = _normed(record(
            lambda: [f32_hex_array(index.expert_tensor("e", 1))[:0],
                     list(index.expert_tensor("e", 1).shape)]))
        out["expert_out_of_range"] = _normed(record(
            lambda: index.expert_tensor("e", 3)))
        out["expert_negative"] = _normed(record(
            lambda: index.expert_tensor("e", -1)))
        out["expert_count_mismatch"] = _normed(record(
            lambda: index.expert_tensor("e", 0, expert_count=4)))
        out["expert_needs_3d"] = _normed(record(
            lambda: index2.expert_tensor("e", 0)))
        out["expert_missing"] = _normed(record(
            lambda: index.expert_tensor("nope", 0)))
        index.close()
        index2.close()
        return out
    cases["expert_paths"] = _normed(record(expert_paths))

    # inspect_gguf 的摘要
    def inspect_probe():
        p = FIX / "inspect.gguf"
        write_gguf(p, [
            ("a", (256, 2), int(GGMLQuantizationType.Q4_K),
             rand_blocks(GGMLQuantizationType.Q4_K, 2, 6).tobytes()),
            ("b", (8,), int(GGMLQuantizationType.F32), b"\x00" * 32),
        ])
        result = gi.inspect_gguf(p)
        result["path"] = norm(result["path"])
        return result
    cases["inspect_gguf"] = _normed(record(inspect_probe))

    # 非量化类型 read_tensor：F16 正常，BF16 走 NotImplementedError
    def unquant_probe():
        p = FIX / "unquant.gguf"
        write_gguf(p, [
            ("f16", (4,), int(GGMLQuantizationType.F16),
             np.arange(4, dtype=np.float16).tobytes()),
            ("bf16", (4,), int(GGMLQuantizationType.BF16), b"\x00" * 8),
        ])
        index = gi.GGUFIndex(p)
        out = {
            "f16_shape": list(index.read_tensor("f16").shape),
            "f16_dtype": str(index.read_tensor("f16").dtype),
            "bf16": _normed(record(lambda: index.read_tensor("bf16"))),
        }
        index.close()
        return out
    cases["unquantized_read"] = _normed(record(unquant_probe))

    return cases


def _metadata_probe(path):
    try:
        index = gi.GGUFIndex(path)
    except BaseException as exc:                        # noqa: BLE001
        return {"error": type(exc).__name__, "message": str(exc)}
    try:
        return {"metadata": {k: _plain(v) for k, v in index.metadata.items()}}
    finally:
        index.close()


def _normed(value):
    """递归把路径字符串里的 '\\' 换成 '/'。"""
    if isinstance(value, str):
        return value.replace("\\", "/")
    if isinstance(value, dict):
        return {k: _normed(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normed(v) for v in value]
    return value


# ------------------------------------------------------------------ main


def main() -> None:
    if FIX.exists():
        shutil.rmtree(FIX)
    FIX.mkdir(parents=True, exist_ok=True)

    expected = {
        "sizes": build_sizes(),
        "tensors": build_tensors(),
        "dequant": build_dequant(),
        "errors": build_errors(),
    }
    OUT.write_text(json.dumps(expected, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"写出 {OUT}")
    print(f"  sizes    = {expected['sizes']['count']} 条"
          f"（可反量化 {len(expected['sizes']['dequantizable_names'])} 种）")
    print(f"  tensors  = {len(expected['tensors'])} 份")
    print(f"  dequant  = {len(expected['dequant'])} 种 × {len(DEQUANT_SEEDS)} 组种子")
    print(f"  errors   = {len(expected['errors'])} 例")
    print(f"  gguf={expected['sizes']['gguf_version']}  numpy={expected['sizes']['numpy_version']}")


if __name__ == "__main__":
    main()