"""deepinfer/moe/memory_backend.py 的对齐基准生成器（纯标准库）。

做法与 oracle_attrdict.py 一致：exec 加载原版源码（绕开 deepinfer 包的
__init__，那里会 import torch），然后跑一批声明式用例，把每一步的结果与
状态快照写成 expected_memory_backend.json。Aether 侧 test_memory_backend.ae
重放同一批用例，逐条字符串比对。

用例分五块：

* local_pending —— LocalPending 的默认值、token 透传、layer_idx。
* unified       —— UnifiedMemoryTransport 的完整操作轨迹（submit / wait /
                    compute / close / mutate），每步记录返回值 + chunks /
                    bytes_staged / peak_inflight / in_flight / _closed / metrics。
* staged        —— StagedTransport 包不同能力的假 client（有/无 compute_chunk、
                    有/无 metrics、有/无 in_flight、supports_concurrent_submit
                    真/假），验证 getattr/hasattr 兜底分支。
* describe      —— describe() 对四种形态 transport 的输出。
* protocol      —— runtime_checkable Protocol 的结构化判定（isinstance）。

Aether 侧的对应关系：
* 假 client 在 .ae 里是真实类，能力差异用「是否实现该方法」表达，
  StagedTransport 用 interface + as? 做结构化判定（等价于 hasattr）。
* metrics() 统一用 json.dumps 比对（Aether 的 json.dumps 与 Python 逐字节一致；
  注意不能比 str(dict)，两边的 dict 字符串形态不同）。
"""

from __future__ import annotations

import copy
import json
import os
import sys
import types
from typing import Any, Sequence

ROOT = os.environ.get("DEEPINFER_ROOT", "X:/DeepInfer-ECS")
SRC = os.path.join(ROOT, "deepinfer", "moe", "memory_backend.py")
OUT = os.path.join(ROOT, "aether", "moe", "expected_memory_backend.json")


def load_module() -> types.ModuleType:
    with open(SRC, "r", encoding="utf-8") as fh:
        src = fh.read()
    mod = types.ModuleType("memory_backend")
    mod.__file__ = SRC
    # dataclasses(slots=True) 会回头查 sys.modules[cls.__module__]，所以必须先登记。
    sys.modules["memory_backend"] = mod
    exec(compile(src, SRC, "exec"), mod.__dict__)
    return mod


# ---------------------------------------------------------------- 假 client --
# 能力矩阵（Aether 侧的同名类必须一一对应）：
#   FullClient             submit/wait/compute/close/metrics + in_flight + concurrent=True
#   NoComputeClient        submit/wait/close/metrics        + in_flight + concurrent=False
#   NoMetricsClient        submit/wait/close                + in_flight
#   BareClient             submit/wait/close                 （无 in_flight / metrics）
#   MetricsNoBackendClient submit/wait/close/metrics         （metrics 里没有 backend）


class FullClient:
    supports_concurrent_submit = True

    def __init__(self) -> None:
        self.in_flight = 2
        self.closed = False
        self.calls: list[list[Any]] = []

    def submit_chunk(self, layer_idx, expert_ids, tokens, counts):
        self.calls.append(["submit", layer_idx])
        return {"kind": "full-pending", "layer": int(layer_idx), "tokens": tokens}

    def wait_chunk(self, pending):
        self.calls.append(["wait"])
        return {"kind": "full-waited", "pending": pending}

    def compute_chunk(self, layer_idx, expert_ids, tokens, counts):
        self.calls.append(["compute", layer_idx])
        return {"kind": "full-computed", "layer": int(layer_idx), "tokens": tokens}

    def close(self):
        self.calls.append(["close"])
        self.closed = True

    def metrics(self):
        return {"backend": "fake_pcie", "chunks": 9, "bytes_staged": 4096}


class NoComputeClient:
    supports_concurrent_submit = False

    def __init__(self) -> None:
        self.in_flight = 0
        self.closed = False

    def submit_chunk(self, layer_idx, expert_ids, tokens, counts):
        return {"kind": "nocompute-pending", "layer": int(layer_idx)}

    def wait_chunk(self, pending):
        return {"kind": "nocompute-waited", "pending": pending}

    def close(self):
        self.closed = True

    def metrics(self):
        return {"backend": "fake_nocompute", "chunks": 1}


class NoMetricsClient:
    supports_concurrent_submit = True

    def __init__(self) -> None:
        self.in_flight = 5
        self.closed = False

    def submit_chunk(self, layer_idx, expert_ids, tokens, counts):
        return {"kind": "nometrics-pending", "layer": int(layer_idx)}

    def wait_chunk(self, pending):
        return {"kind": "nometrics-waited", "pending": pending}

    def close(self):
        self.closed = True


class BareClient:
    def __init__(self) -> None:
        self.closed = False

    def submit_chunk(self, layer_idx, expert_ids, tokens, counts):
        return {"kind": "bare-pending", "layer": int(layer_idx)}

    def wait_chunk(self, pending):
        return {"kind": "bare-waited", "pending": pending}

    def close(self):
        self.closed = True


class MetricsNoBackendClient:
    def __init__(self) -> None:
        self.closed = False

    def submit_chunk(self, layer_idx, expert_ids, tokens, counts):
        return {"kind": "mnb-pending"}

    def wait_chunk(self, pending):
        return {"kind": "mnb-waited"}

    def close(self):
        self.closed = True

    def metrics(self):
        return {"chunks": 3, "peak_inflight": 7}


CLIENTS = {
    "full": FullClient,
    "nocompute": NoComputeClient,
    "nometrics": NoMetricsClient,
    "bare": BareClient,
    "metrics_no_backend": MetricsNoBackendClient,
}


# ------------------------------------------------------------------- 工具 --
def err_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}:{exc}"


def snap(transport) -> dict[str, Any]:
    """UnifiedMemoryTransport 的状态快照。"""
    return {
        "chunks": transport.chunks,
        "bytes_staged": transport.bytes_staged,
        "peak_inflight": transport.peak_inflight,
        "in_flight": transport.in_flight,
        "closed": transport._closed,
        "metrics": json.dumps(transport.metrics()),
    }


# --------------------------------------------------------------- 用例生成 --
def case_local_pending(mb) -> dict[str, Any]:
    out: dict[str, Any] = {}

    p = mb.LocalPending(tokens=[1, 2, 3])
    out["default_layer"] = {
        "layer_idx": p.layer_idx,
        "wait": p.wait(),
    }

    p2 = mb.LocalPending(tokens={"a": 1}, layer_idx=7)
    out["explicit_layer"] = {
        "layer_idx": p2.layer_idx,
        "wait": p2.wait(),
    }

    # None 也是合法 token：wait() 原样返回 None，不会变成别的。
    p3 = mb.LocalPending(tokens=None, layer_idx=0)
    out["none_token"] = {"wait_is_none": p3.wait() is None}

    return out


# UnifiedMemoryTransport 的操作轨迹。两边跑同一串 op：
#   ["submit", layer] ["wait"] ["compute", layer] ["close"] ["mutate"]
# 每步之后记 result + snap()。
UNIFIED_OPS: list[list[Any]] = [
    ["submit", 0],
    ["submit", 3],
    ["wait"],
    ["wait"],
    ["wait"],  # 超出：in_flight 夹到 0
    ["compute", 5],
    ["mutate"],  # 改 tokens 内容，验证零拷贝
    ["wait"],  # 拿到的是改后的值
    ["close"],
    ["submit", 9],  # 关闭后报错
    ["wait"],  # 关闭不影响 wait
]


def case_unified(mb) -> dict[str, Any]:
    out: dict[str, Any] = {}

    t = mb.UnifiedMemoryTransport()
    out["defaults"] = {
        "name": t.name,
        "supports_concurrent_submit": t.supports_concurrent_submit,
        "state": snap(t),
    }

    tokens: dict[str, Any] = {"a": 1}
    holders: list[Any] = []
    trace: list[dict[str, Any]] = []
    for op in UNIFIED_OPS:
        kind = op[0]
        try:
            if kind == "submit":
                pending = t.submit_chunk(int(op[1]), [0, 2], tokens, [1, 1])
                holders.append(pending)
                result: Any = {
                    "pending_tokens": pending.tokens,
                    "pending_layer": pending.layer_idx,
                    "wait_value": pending.wait(),
                }
            elif kind == "wait":
                result = t.wait_chunk(holders[-1])
            elif kind == "compute":
                result = t.compute_chunk(int(op[1]), [1], tokens, [2])
            elif kind == "close":
                t.close()
                result = "closed"
            elif kind == "mutate":
                tokens["a"] = 99
                result = "mutated"
            else:  # pragma: no cover - 防御
                raise AssertionError(kind)
            # 深拷贝：tokens 是共享对象，后面 mutate 会改到已记录的历史结果。
            entry = {"op": kind, "result": copy.deepcopy(result), "state": snap(t)}
        except Exception as exc:  # noqa: BLE001 - 故意把异常当结果比
            entry = {"op": kind, "error": err_text(exc), "state": snap(t)}
        trace.append(entry)
    out["trace"] = trace

    # 关闭后再 close() 是幂等的（Python 只是把标志再置一次 true）。
    t2 = mb.UnifiedMemoryTransport()
    t2.close()
    t2.close()
    out["double_close"] = {"closed": t2._closed, "state": snap(t2)}

    # peak_inflight 单调不减：连续 4 次不 wait 的 submit。
    t3 = mb.UnifiedMemoryTransport()
    peaks: list[int] = []
    for i in range(4):
        t3.submit_chunk(i, [], tokens, [])
        peaks.append(t3.peak_inflight)
    out["peak_monotonic"] = {"peaks": peaks, "final_state": snap(t3)}

    return out


STAGED_OPS: list[list[Any]] = [
    ["submit", 1],
    ["wait"],
    ["compute", 2],
    ["close"],
]


def case_staged(mb, tag: str) -> dict[str, Any]:
    client = CLIENTS[tag]()
    t = mb.StagedTransport(client=client)
    out: dict[str, Any] = {
        "name": t.name,
        "supports_concurrent_submit": t.supports_concurrent_submit,
        "in_flight": t.in_flight,
        "metrics": json.dumps(t.metrics()),
    }

    tokens: dict[str, Any] = {"b": 2}
    pending_holder: list[Any] = []
    trace: list[dict[str, Any]] = []
    for op in STAGED_OPS:
        kind = op[0]
        try:
            if kind == "submit":
                pending_holder.append(
                    t.submit_chunk(int(op[1]), [3], tokens, [1])
                )
                result: Any = pending_holder[-1]
            elif kind == "wait":
                result = t.wait_chunk(pending_holder[-1])
            elif kind == "compute":
                result = t.compute_chunk(int(op[1]), [3], tokens, [1])
            else:
                t.close()
                result = "closed"
            entry = {"op": kind, "result": copy.deepcopy(result)}
        except Exception as exc:  # noqa: BLE001
            entry = {"op": kind, "error": err_text(exc)}
        trace.append(entry)

    out["trace"] = trace
    out["client_closed"] = bool(getattr(client, "closed", False))
    out["after"] = {
        "in_flight": t.in_flight,
        "supports_concurrent_submit": t.supports_concurrent_submit,
        "metrics": json.dumps(t.metrics()),
    }
    return out


# describe() 的四种形态（Aether 侧同名类一一对应）。
class NamedOnly:
    name = "proto_x"


class Nameless:
    pass


class MetricsStaging:
    def metrics(self):
        return {"staging_required": True}


class MetricsNoStaging:
    def metrics(self):
        return {"staging_required": False}


class ConcurrentOnly:
    name = "conc"
    supports_concurrent_submit = True


DESCRIBE_OBJECTS = {
    "unified": lambda mb: mb.UnifiedMemoryTransport(),
    "staged_full": lambda mb: mb.StagedTransport(client=FullClient()),
    "staged_bare": lambda mb: mb.StagedTransport(client=BareClient()),
    "named_only": lambda mb: NamedOnly(),
    "nameless": lambda mb: Nameless(),
    "metrics_staging": lambda mb: MetricsStaging(),
    "metrics_no_staging": lambda mb: MetricsNoStaging(),
    "concurrent_only": lambda mb: ConcurrentOnly(),
    "int_value": lambda mb: 42,
}


def case_describe(mb) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tag, factory in DESCRIBE_OBJECTS.items():
        obj = factory(mb)
        out[tag] = {
            "describe": json.dumps(mb.describe(obj)),
            "type_name": type(obj).__name__,
        }
    return out


def case_protocol(mb) -> dict[str, Any]:
    flat = mb.describe(3)  # 只为确认 describe 能容忍非 transport
    return {
        "unified": isinstance(mb.UnifiedMemoryTransport(), mb.ExpertTransport),
        "staged": isinstance(mb.StagedTransport(client=FullClient()), mb.ExpertTransport),
        "local_pending": isinstance(mb.LocalPending([1]), mb.ExpertTransport),
        "named_only": isinstance(NamedOnly(), mb.ExpertTransport),
        "int": isinstance(3, mb.ExpertTransport),
        "describe_int": json.dumps(flat),
    }


def main() -> None:
    mb = load_module()

    payload: dict[str, Any] = {
        "source": os.path.relpath(SRC, ROOT).replace("\\", "/"),
        "local_pending": case_local_pending(mb),
        "unified": case_unified(mb),
        "staged": {},
        "describe": case_describe(mb),
        "protocol": case_protocol(mb),
    }
    for tag in CLIENTS:
        payload["staged"][tag] = case_staged(mb, tag)

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    total = 0
    total += len(payload["local_pending"]) * 2
    total += 2 + len(payload["unified"]["trace"]) * 7
    total += 2 + len(payload["staged"]) * 4
    total += len(payload["describe"]) * 2
    total += 6
    print(f"wrote {OUT}")
    print(f"case groups: local_pending=3 unified_trace={len(payload['unified']['trace'])} "
          f"staged={len(payload['staged'])} describe={len(payload['describe'])}")
    print(f"approx assertions: {total}")


if __name__ == "__main__":
    main()
