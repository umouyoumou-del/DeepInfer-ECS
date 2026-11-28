"""deepinfer/environ.py 的对齐基准生成器（纯标准库）。

做法与 oracle_memory_backend.py 一致：exec 加载原版源码，跑一批声明式用例，
把结果写成 expected_environ.json；Aether 侧 test_environ.ae 重放同一批用例，
逐条字符串比对。

这个模块的特殊之处在于它几乎全是**元编程**：EnvVar 是非数据描述符，靠
__set_name__ 登记名字、靠 __get__ 拦截读取、靠 setattr 把解析结果覆盖到类属性
上做缓存。Aether 没有描述符协议，对应形态是「显式注册 + 显式惰性求值 + 显式
缓存表」，所以对齐测试不比对实现结构，只比对**可观察语义**：

    同一串原始输入 → 同一个值 / 同一个异常
    解析过一次就不再看环境变量（除非 rearm）
    rearm / rearm_all 让下一次读取重新解析
    跨条目依赖（MAX_BACKTRACKING → USE_NEXTN_DECODE 等）在读取时求值，且 or 短路

用例分八块：

* parsers     —— 59 个条目 × 17 种原始输入，直接调 entry.init(raw)，覆盖所有工厂
                 方法和失败分支（这一块不碰环境变量，纯函数级）。
* defaults    —— 干净环境下逐个读取 59 个条目，记录默认值。
* resolve_set —— 每个条目设一个代表值后重新读取，记录解析结果。
* cache       —— 缓存 / rearm / rearm(未知名字) 的语义。
* cross_dep   —— 跨条目依赖与 or 短路，附带「哪些条目已被解析」的观测。
* parsers_dep —— 依赖型条目在 accelerator=ascend、nextn=3 下的解析矩阵。
* errors      —— 注册表级读取的异常包装（名字前缀）与「失败不缓存」。
* meta        —— 条目注册顺序、数量、模块常量。
"""

from __future__ import annotations

import json
import os
import sys
import types
from datetime import timedelta
from typing import Any

ROOT = os.environ.get("DEEPINFER_ROOT", "X:/DeepInfer-ECS")
SRC = os.path.join(ROOT, "deepinfer", "environ.py")
OUT = os.path.join(ROOT, "aether", "expected_environ.json")


def load_module() -> types.ModuleType:
    with open(SRC, "r", encoding="utf-8") as fh:
        src = fh.read()
    mod = types.ModuleType("environ")
    mod.__file__ = SRC
    sys.modules["environ"] = mod
    exec(compile(src, SRC, "exec"), mod.__dict__)
    return mod


environ = load_module()
envs = environ.envs
DESCRIPTORS = environ._descriptors


# ------------------------------------------------------------------ 编码 --
def enc(v: Any) -> dict[str, Any]:
    """把返回值编码成 Aether 侧也能重建的比较形态。

    数字统一走 str()：避免 json 对浮点的格式化差异（Python 写 14400.0，
    Go 侧可能写 14400）。str() 两边一致（已实测 1800.0 / 1.2 / 0.5 / nan）。
    timedelta 与 tuple 展开成显式结构，Aether 侧用 as? 判定后同样展开。
    """
    if v is None:
        return {"kind": "None", "value": None}
    if isinstance(v, bool):
        return {"kind": "bool", "value": v}
    if isinstance(v, int):
        return {"kind": "int", "value": str(v)}
    if isinstance(v, float):
        return {"kind": "float", "value": str(v)}
    if isinstance(v, str):
        return {"kind": "str", "value": v}
    if isinstance(v, timedelta):
        return {"kind": "timedelta", "value": str(v.total_seconds())}
    if isinstance(v, tuple):
        return {"kind": "tuple", "value": [enc(x) for x in v]}
    return {"kind": type(v).__name__, "value": repr(v)}


def resolved_names() -> list[str]:
    """已被解析并缓存到类属性上的条目（值不再是描述符本身）。"""
    out = []
    for name in DESCRIPTORS:
        if not isinstance(envs.__dict__.get(name), environ.EnvVar):
            out.append(name)
    return sorted(out)


def wipe_env() -> None:
    """把本模块声明的所有变量从进程环境里摘掉，模拟「干净环境」。"""
    for name in DESCRIPTORS:
        os.environ.pop(name, None)


def rearm_all() -> None:
    environ.rearm_all()


def read(name: str) -> Any:
    return getattr(envs, name)


# ------------------------------------------------------- 原始输入矩阵 --
# 17 种原始输入，覆盖 _bool/_int/_float/_str/choice/`float|tuple[float, ...]`
# 的成功与失败分支。None 表示「环境变量未设置」。
RAW_CASES: list[Any] = [
    None,
    "",
    "0",
    "1",
    " 5 ",
    "1_000",
    "-3",
    "0.5",
    "abc",
    "false",
    "False",
    "true",
    "TRUE",
    "off",
    "mask",
    "bogus",
    "0.5,0.6",
]

# 依赖型条目：解析时会回头读另外两个条目（见源码 136-159 行）。
DEPENDENT = [
    "DEEPINFER_MAX_BACKTRACKING_TOKENS",
    "DEEPINFER_ENGRAM_FORCE_GPU_STORAGE",
    "DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE",
]

# resolve_set 用的代表值。注意跨条目的相互影响，这里刻意挑成互相自洽的一组：
#   USE_NEXTN_DECODE=3   → MAX_BACKTRACKING 的 raw "2" 被抬到 4；
#                           CONFIDENCE 的 raw 必须是 3 个元素。
#   ACCELERATOR="cuda"   → ENGRAM_FORCE_GPU_STORAGE 的 raw "0" 说了算（False）。
SET_RAWS: dict[str, str] = {
    "DEEPINFER_ACCELERATOR": "cuda",
    "DEEPINFER_COMPUTE_SUM_SMALLER_PROBS": "1",
    "DEEPINFER_JIT_CACHE_DIR": "cache/dir",
    "DEEPINFER_NCCL_NUM_SMS": "17",
    "DEEPINFER_USERBUFFER_COMM_SMS": "17",
    "DEEPINFER_GLOO_TIMEOUT": "60",
    "DEEPINFER_REARRANGE_P2P_GROUPS": "17",
    "DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS": "17",
    "DEEPINFER_EXPERT_COUNT_WINDOW_SIZE": "17",
    "DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL": "17",
    "DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE": "1",
    "DEEPINFER_MOE_LB_STAT_INTERVAL": "17",
    "DEEPINFER_FORCE_IMBALANCE_RATIO": "0.75",
    "DEEPINFER_FORCE_LOAD_BALANCE": "1",
    "DEEPINFER_SHOW_EPLB_DETAIL": "1",
    "DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K": "9",
    "DEEPINFER_INDEX_ATTN_MEMORY_LIMIT": "17",
    "DEEPINFER_USE_NEXTN_DECODE": "3",
    "DEEPINFER_ENABLE_MTP_VARLEN": "1",
    "DEEPINFER_MAX_BACKTRACKING_TOKENS": "2",
    "DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE": "0.5,0.6,0.7",
    "DEEPINFER_ENGRAM_PAD_TOKEN": "17",
    "DEEPINFER_ENGRAM_FORCE_GPU_STORAGE": "0",
    "DEEPINFER_SAMPLER_FORCE_TOPK": "17",
    "DEEPINFER_DECODE_TOKEN_BLACKLIST": "hello",
    "DEEPINFER_ENFORCE_EAGER": "1",
    "DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL": "17",
    "DEEPINFER_DFLASH_ENFORCE_EAGER": "1",
    "DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL": "17",
    "DEEPINFER_DECODE_PERF_CACHE_DIR": "cache/dir",
    "DEEPINFER_DECODE_PERF_CACHE_TTL_SEC": "17",
    "DEEPINFER_NUM_STATE_SLOTS_RATIO": "0.75",
    "DEEPINFER_PREFILL_STORE_EXTRA_STATE": "1",
    "DEEPINFER_PREFILL_STORE_EXTRA_SIZE": "17",
    "DEEPINFER_XGRAMMAR_DEBUG": "1",
    "DEEPINFER_XGRAMMAR_TIMEOUT": "17",
    "DEEPINFER_XGRAMMAR_DISABLE_CACHE": "1",
    "DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES": "17",
    "DEEPINFER_SO_BUILDER_CPUS": "17",
    "DEEPINFER_PREFILL_ATTEMPT_INTERVAL": "17",
    "DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL": "17",
    "DEEPINFER_ZERO_OVERHEAD_SCHEDULING": "1",
    "DEEPINFER_LOGGING_INTERVAL_STEP": "17",
    "DEEPINFER_NCCL_MEMORY_SAMPLE_INTERVAL_STEPS": "17",
    "DEEPINFER_RINGBUFFER_WARNING_INTERVAL": "17",
    "DEEPINFER_GC_INTERVAL_STEP": "17",
    "DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE": "mask",
    "DEEPINFER_YOCO_PREFILL_KEEP_TOKENS": "17",
    "DEEPINFER_BATCH_INVARIANT": "1",
    "DEEPINFER_DISABLE_SYNC_GUARD": "1",
    "DEEPINFER_PROFILE_TORCH_CUDA_MEMORY": "cache/dir",
    "DEEPINFER_ENABLE_MEMORY_TRACING": "1",
    "DEEPINFER_PROFILE_HTTP_ENABLE": "1",
    "DEEPINFER_PROFILE_HTTP_PORT_BASE": "17",
    "DEEPINFER_TORCH_PROFILER_DIR": "hello",
    "DEEPINFER_USE_MULTIMODAL_POOL": "1",
    "DEEPINFER_MULTIMODAL_POOL_SIZE_GB": "17",
    "DEEPINFER_MULTI_MODAL_BUFFER_SIZE": "17",
    "DEEPINFER_MULTI_MODAL_WORKER_TIMEOUT": "0.75",
}


# ---------------------------------------------------------------- 各分块 --
def build_parsers() -> dict[str, Any]:
    """条目级：直接把原始输入喂给 entry.init，不经过环境变量。"""
    # 依赖型条目（MAX_BACKTRACKING 等）在 init 内部会回头读另外两个条目，
    # 所以这里也要求干净环境，否则基准会随外面 shell 的环境变量漂移。
    wipe_env()
    rearm_all()
    out: dict[str, Any] = {}
    for name, descriptor in DESCRIPTORS.items():
        cases = []
        for raw in RAW_CASES:
            try:
                cases.append({"raw": raw, "ok": True, **enc(descriptor.init(raw))})
            except Exception as e:  # noqa: BLE001
                cases.append(
                    {
                        "raw": raw,
                        "ok": False,
                        "kind": type(e).__name__,
                        "value": None,
                    }
                )
        out[name] = cases
    return out


def build_defaults() -> dict[str, Any]:
    wipe_env()
    rearm_all()
    return {name: enc(read(name)) for name in DESCRIPTORS}


def build_resolve_set() -> dict[str, Any]:
    missing = sorted(set(DESCRIPTORS) - set(SET_RAWS))
    extra = sorted(set(SET_RAWS) - set(DESCRIPTORS))
    if missing or extra:
        raise SystemExit(f"SET_RAWS 与条目表不一致：缺 {missing}，多 {extra}")
    for name, raw in SET_RAWS.items():
        os.environ[name] = raw
    rearm_all()
    return {name: enc(read(name)) for name in DESCRIPTORS}


def build_cache() -> dict[str, Any]:
    """缓存语义：读一次之后再改环境变量不会变，rearm 后才会变。"""
    name = "DEEPINFER_NCCL_NUM_SMS"
    out: dict[str, Any] = {}
    rearm_all()
    os.environ[name] = "11"
    out["first"] = enc(read(name))
    os.environ[name] = "22"
    out["second_after_env_change"] = enc(read(name))
    out["resolved_before_rearm"] = name in resolved_names()
    environ.rearm(name)
    out["resolved_after_rearm"] = name in resolved_names()
    out["third_after_rearm"] = enc(read(name))

    # rearm(未知名字) 抛 KeyError
    try:
        environ.rearm("DEEPINFER_DOES_NOT_EXIST")
        out["unknown_rearm"] = {"ok": True}
    except Exception as e:  # noqa: BLE001
        out["unknown_rearm"] = {"ok": False, "kind": type(e).__name__}

    # rearm 一个从未解析过的条目：不报错，下次读取照常解析
    fresh = "DEEPINFER_MULTIMODAL_POOL_SIZE_GB"
    environ.rearm(fresh)
    out["rearm_unresolved_ok"] = True
    out["rearm_unresolved_value"] = enc(read(fresh))
    return out


def build_cross_dep() -> dict[str, Any]:
    """跨条目依赖：读取时才求值，or 会短路。"""
    out: dict[str, Any] = {}
    nxt = "DEEPINFER_USE_NEXTN_DECODE"
    acc = "DEEPINFER_ACCELERATOR"
    bt = "DEEPINFER_MAX_BACKTRACKING_TOKENS"
    conf = "DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE"
    eng = "DEEPINFER_ENGRAM_FORCE_GPU_STORAGE"

    # 1) raw 低于 nextn+1 时被抬高
    rearm_all()
    os.environ[nxt] = "3"
    os.environ[bt] = "2"
    out["backtracking_raised"] = enc(read(bt))
    out["nextn_resolved_by_backtracking"] = nxt in resolved_names()

    # 2) raw 高于 nextn+1 时保持原值
    rearm_all()
    os.environ[bt] = "9"
    out["backtracking_kept"] = enc(read(bt))

    # 3) confidence 的元素个数必须等于 nextn
    rearm_all()
    os.environ[conf] = "0.5,0.6,0.7"
    out["confidence_tuple"] = enc(read(conf))

    # 4) or 短路：raw 为真时不去读 ACCELERATOR
    rearm_all()
    os.environ[eng] = "1"
    out["engram_truthy"] = enc(read(eng))
    out["accelerator_resolved_when_truthy"] = acc in resolved_names()

    # 5) raw 为假时才去读 ACCELERATOR（此时它已是 ascend）
    rearm_all()
    os.environ[acc] = "ascend"
    os.environ[eng] = "0"
    out["engram_falsy_with_ascend"] = enc(read(eng))
    out["accelerator_resolved_when_falsy"] = acc in resolved_names()

    # 6) raw 为假且 ACCELERATOR 不是 ascend
    rearm_all()
    os.environ[acc] = "nvidia"
    os.environ[eng] = "0"
    out["engram_falsy_with_nvidia"] = enc(read(eng))
    return out


def build_parsers_dep() -> dict[str, Any]:
    """依赖型条目在 accelerator=ascend、nextn=3 下的解析矩阵。"""
    os.environ["DEEPINFER_ACCELERATOR"] = "ascend"
    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "3"
    rearm_all()
    out: dict[str, Any] = {}
    for name in DEPENDENT:
        descriptor = DESCRIPTORS[name]
        cases = []
        for raw in RAW_CASES:
            try:
                cases.append({"raw": raw, "ok": True, **enc(descriptor.init(raw))})
            except Exception as e:  # noqa: BLE001
                cases.append({"raw": raw, "ok": False, "kind": type(e).__name__, "value": None})
        out[name] = cases
    return out


# 注册表级读取的异常包装。exact_message=False 的用例里，消息尾段来自内建的
# int() / float()，两个语言的文本不同，只比较异常类型与 "<名字>: " 前缀。
ERROR_CASES: list[dict[str, Any]] = [
    {"name": "DEEPINFER_NCCL_NUM_SMS", "raw": "abc", "exact_message": False},
    {"name": "DEEPINFER_NUM_STATE_SLOTS_RATIO", "raw": "x", "exact_message": False},
    {"name": "DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "raw": "bogus", "exact_message": True},
    {
        "name": "DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE",
        "raw": "0.5,0.6",
        "exact_message": True,
    },
]


def build_errors() -> list[dict[str, Any]]:
    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "3"
    out = []
    for case in ERROR_CASES:
        rearm_all()
        os.environ[case["name"]] = case["raw"]
        record: dict[str, Any] = {
            "name": case["name"],
            "raw": case["raw"],
            "exact_message": case["exact_message"],
        }
        try:
            read(case["name"])
            record["ok"] = True
            record["kind"] = None
            record["message"] = None
        except Exception as e:  # noqa: BLE001
            record["ok"] = False
            record["kind"] = type(e).__name__
            record["message"] = str(e)
        # 失败不缓存：异常抛出后条目仍未解析
        record["resolved_after_error"] = case["name"] in resolved_names()
        out.append(record)
    return out


def build_meta() -> dict[str, Any]:
    return {
        "names": list(DESCRIPTORS.keys()),
        "count": len(DESCRIPTORS),
        "const_default_prefill_max_sum_seqlensk": str(environ.DEFAULT_PREFILL_MAX_SUM_SEQLEN_K),
        "dependent": DEPENDENT,
    }


def main() -> None:
    payload: dict[str, Any] = {
        "source": "deepinfer/environ.py",
        "raw_cases": RAW_CASES,
        "set_raws": SET_RAWS,
        "parsers": build_parsers(),
        "defaults": build_defaults(),
        "resolve_set": build_resolve_set(),
        "cache": build_cache(),
        "cross_dep": build_cross_dep(),
        "parsers_dep": build_parsers_dep(),
        "errors": build_errors(),
        "meta": build_meta(),
    }
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, sort_keys=False)
        fh.write("\n")
    counts = {
        "parsers": len(payload["parsers"]),
        "defaults": len(payload["defaults"]),
        "resolve_set": len(payload["resolve_set"]),
    }
    print(f"写入 {OUT}")
    print(f"条目数 {counts}")
    print(f"注册顺序前 3 / 后 3：{payload['meta']['names'][:3]} ... {payload['meta']['names'][-3:]}")


if __name__ == "__main__":
    main()
