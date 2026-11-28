"""moe/expert_worker_pool.py 的对拍基准（纯标准库）。

原模块只有两个外部依赖，都在 ``nccl_expert_transport`` 里：

* ``PendingRemoteChunk``（``slots`` 式 dataclass，``owner`` 字段可赋值）
* ``NCCLExpertClient``（只是类型提示，运行时不求值）

``nccl_expert_transport.py`` 本身 ``import torch``，而本机没有 torch。所以照
``oracle_olmoe_spec.py`` 的手法：把 ``deepinfer`` / ``deepinfer.moe`` /
``deepinfer.moe.nccl_expert_transport`` 三个键塞进 ``sys.modules`` 当桩包，再
``exec`` 直接执行 ``expert_worker_pool.py`` 源码。

``expert_worker_pool.py`` 开了 ``from __future__ import annotations``，注解是
字符串、运行时不求值，桩模块只要提供 ``PendingRemoteChunk`` 这个名字即可。

输出刻意做成**结构化字段**而不是拼好的文本，这样 Aether 侧可以逐字段断言，
不受两语言 repr / 浮点格式差异影响：

``owners``   每次 submit 落在哪个 client（下标；``None`` 表示 owner 读不到）
``waits``    每次 wait 拿到的 token
``errors``   每次操作抛出的 ``{op, kind, message}``
``metrics``  ``metrics()`` 的规整快照（数值统一 ``str()``）
``closed``   每个 client 的 ``close_calls`` / ``closed``

产物 ``expected_expert_worker_pool.json`` 供 ``test_expert_worker_pool.ae`` 比对。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # X:/DeepInfer-ECS
SRC = ROOT / "deepinfer" / "moe" / "expert_worker_pool.py"
OUT = HERE / "expected_expert_worker_pool.json"


# ------------------------------------------------------------ 桩包与加载 --

class PendingRemoteChunk:  # noqa: D101 - 只用于满足注解里的名字
    pass


_pkg = types.ModuleType("deepinfer")
_pkg.__path__ = []
_moe = types.ModuleType("deepinfer.moe")
_moe.__path__ = []
_transport = types.ModuleType("deepinfer.moe.nccl_expert_transport")
_transport.PendingRemoteChunk = PendingRemoteChunk

sys.modules["deepinfer"] = _pkg
sys.modules["deepinfer.moe"] = _moe
sys.modules["deepinfer.moe.nccl_expert_transport"] = _transport

_mod = types.ModuleType("deepinfer.moe.expert_worker_pool")
_mod.__file__ = str(SRC)
sys.modules["deepinfer.moe.expert_worker_pool"] = _mod
exec(compile(SRC.read_text(encoding="utf-8"), str(SRC), "exec"), _mod.__dict__)

PooledExpertClient = _mod.PooledExpertClient


# ------------------------------------------------------------------ 编码 --

def enc(value):
    """int/float 统一 str()，规避 JSON 浮点格式化差异。"""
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
    if isinstance(value, dict):
        return {k: enc(v) for k, v in value.items()}
    return str(value)


# --------------------------------------------------------------- pending --

class FakePending:
    """形状与 PendingRemoteChunk 一致：``owner`` 是普通字段，wait() 无参。"""

    owner = None

    def __init__(self, client, layer_idx, tokens) -> None:
        self.owner = client
        self.layer = layer_idx
        self.tokens = tokens

    def wait(self):
        return self.tokens

    def do_wait(self):
        return self.tokens


class SealedPending:
    """slots 式：没有 owner 字段，赋值抛 AttributeError。"""

    __slots__ = ("layer", "tokens")

    def __init__(self, client, layer_idx, tokens) -> None:
        self.layer = layer_idx
        self.tokens = tokens

    def wait(self):
        return self.tokens

    def do_wait(self):
        return self.tokens


# -------------------------------------------------------------- 假 client --

class FakeClient:
    """与 tests/moe/test_expert_worker_pool.py 的 _FakeClient 同形。"""

    supports_concurrent_submit = True
    in_flight: int

    def __init__(self, name: str, *, sealed: bool = False) -> None:
        self.name = name
        self.in_flight = 0
        self.submitted = 0
        self.requests = 0
        self.bytes_sent = 0
        self.bytes_received = 0
        self.closed = False
        self.close_calls = 0
        self.sealed = sealed

    def _bump(self, delta: int) -> None:
        self.in_flight = max(0, self.in_flight + delta)

    def submit_chunk(self, layer_idx, expert_ids, tokens, counts):
        self.submitted += 1
        self._bump(1)
        if self.sealed:
            return SealedPending(self, layer_idx, tokens)
        return FakePending(self, layer_idx, tokens)

    def wait_chunk(self, pending):
        self._bump(-1)
        self.requests += 1
        self.bytes_sent += 10
        self.bytes_received += 20
        return pending

    def close(self):
        self.close_calls += 1
        self.closed = True

    def metrics(self):
        return {
            "requests": self.requests,
            "bytes_sent": self.bytes_sent,
            "bytes_received": self.bytes_received,
        }


class ActiveOnlyClient(FakeClient):
    """只有私有 _active_sends，没有 in_flight —— 走 getattr 兜底。"""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        del self.in_flight
        self._active_sends = 0

    def _bump(self, delta: int) -> None:
        self._active_sends = max(0, self._active_sends + delta)


class NoInFlightClient(FakeClient):
    """既没有 in_flight 也没有 _active_sends —— 回退到 0。"""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        del self.in_flight

    def _bump(self, delta: int) -> None:
        pass


class StrInFlightClient(FakeClient):
    """in_flight 是字符串 "2" —— int() 转成 2。"""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.in_flight = "2"

    def _bump(self, delta: int) -> None:
        self.in_flight = str(max(0, int(self.in_flight) + delta))


class FloatInFlightClient(FakeClient):
    """in_flight 是 2.7 —— int() 截断成 2。"""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.in_flight = 2.7

    def _bump(self, delta: int) -> None:
        self.in_flight = max(0.0, self.in_flight - 0.5)


class BadStrInFlightClient(FakeClient):
    """in_flight 是不可解析的字符串 —— int() 抛 ValueError 后返回 0。"""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.in_flight = "n/a"

    def _bump(self, delta: int) -> None:
        pass


class MetricsAbsentClient(FakeClient):
    """没有 metrics 方法。"""

    metrics = None


class MetricsRaiseClient(FakeClient):
    def metrics(self):
        raise RuntimeError(f"{self.name}: metrics exploded")


class CloseRaiseClient(FakeClient):
    def close(self):
        self.close_calls += 1
        raise RuntimeError(f"{self.name}: close failed")


class SparseMetricsClient(FakeClient):
    """metrics 只给 requests，其余键缺失 —— totals 按 0 计。"""

    def metrics(self):
        return {"requests": self.requests}


# ---------------------------------------------------------------- 工具箱 --

def owner_index(pool, pending):
    """把 pending.owner 映射回 client 在池里的下标；读不到返回 None。"""
    try:
        owner = getattr(pending, "owner", None)
    except Exception:  # noqa: BLE001
        return None
    if owner is None:
        return None
    for index, client in enumerate(pool.clients):
        if client is owner:
            return index
    return "unknown"


def pool_metrics(pool):
    """把 metrics() 的返回值规整成可 JSON 比的形状。"""
    raw = pool.metrics()
    out = {
        "keys": list(raw.keys()),
        "strategy": enc(raw.get("strategy")),
        "workers": enc(raw.get("workers")),
        "submitted": enc(raw.get("submitted")),
        "assigned": enc(raw.get("assigned")),
        "imbalance": enc(raw.get("imbalance")),
        "requests": enc(raw.get("requests")),
        "bytes_sent": enc(raw.get("bytes_sent")),
        "bytes_received": enc(raw.get("bytes_received")),
    }
    workers = []
    for entry in raw.get("per_worker", []):
        row = {
            "index": enc(entry.get("index")),
            "type": enc(entry.get("type")),
            "assigned": enc(entry.get("assigned")),
            "in_flight": enc(entry.get("in_flight")),
        }
        if "metrics" in entry:
            row["metrics"] = enc(entry["metrics"])
        if "metrics_error" in entry:
            row["metrics_error"] = enc(entry["metrics_error"])
        workers.append(row)
    out["per_worker"] = workers
    return out


def closed_state(clients):
    return [
        {"name": c.name, "close_calls": enc(getattr(c, "close_calls", 0)),
         "closed": bool(getattr(c, "closed", False))}
        for c in clients
    ]


# ---------------------------------------------------------------- 用例 --

expect = {}


class Recorder:
    def __init__(self) -> None:
        self.owners = []
        self.waits = []
        self.errors = []
        self.extra = {}

    def submit(self, pool, layer_idx=0, tokens="t", expert_ids=(1,), counts=(1,)):
        try:
            pending = pool.submit_chunk(layer_idx, list(expert_ids), tokens, list(counts))
        except Exception as exc:  # noqa: BLE001
            self.errors.append({"op": "submit", "kind": type(exc).__name__,
                                "message": str(exc)})
            return None
        self.owners.append(owner_index(pool, pending))
        return pending

    def wait(self, pool, pending):
        try:
            out = pool.wait_chunk(pending)
        except Exception as exc:  # noqa: BLE001
            self.errors.append({"op": "wait", "kind": type(exc).__name__,
                                "message": str(exc)})
            return None
        self.waits.append(getattr(out, "tokens", getattr(out, "tokens", None)))
        return out

    def compute(self, pool, **kwargs):
        try:
            return pool.compute_chunk(
                kwargs.get("layer_idx", 0), list(kwargs.get("expert_ids", (1,))),
                kwargs.get("tokens", "t"), list(kwargs.get("counts", (1,))),
            )
        except Exception as exc:  # noqa: BLE001
            self.errors.append({"op": "compute", "kind": type(exc).__name__,
                                "message": str(exc)})
            return None

    def snapshot(self, pool, clients):
        return {
            "owners": [enc(o) for o in self.owners],
            "waits": [enc(w) for w in self.waits],
            "errors": self.errors,
            "metrics": pool_metrics(pool),
            "closed": closed_state(clients),
            "extra": self.extra,
        }


def scenario(name: str, build, script) -> None:
    """build() -> (pool, clients)。构造失败直接记 ValueError/RuntimeError。"""
    record = {}
    try:
        pool, clients = build()
    except Exception as exc:  # noqa: BLE001
        expect[name] = {"ctor_error": {"kind": type(exc).__name__,
                                       "message": str(exc)}}
        return
    try:
        rec = Recorder()
        script(pool, clients, rec)
        record = rec.snapshot(pool, clients)
    except Exception as exc:  # noqa: BLE001
        record["script_error"] = {"kind": type(exc).__name__, "message": str(exc)}
    expect[name] = record


# ---- 1/2. 构造参数校验 ----
scenario("ctor_empty", lambda: (PooledExpertClient([]), []), lambda p, c, r: None)


def _ctor_bad():
    return PooledExpertClient([FakeClient("a")], strategy="random"), []


scenario("ctor_bad_strategy", _ctor_bad, lambda p, c, r: None)


# ---- 3. least_in_flight：最忙的跳过 ----
def build_lif():
    cs = [FakeClient("a"), FakeClient("b")]
    return PooledExpertClient(cs), cs


def script_lif(pool, clients, rec):
    p1 = rec.submit(pool, tokens="t1", expert_ids=(1,))
    rec.extra["in_flight_after_1"] = enc(pool._in_flight(clients[0]))
    p2 = rec.submit(pool, tokens="t2", expert_ids=(2,))
    rec.wait(pool, p1)
    p3 = rec.submit(pool, tokens="t3", expert_ids=(3,))
    rec.extra["pending_types"] = [
        type(p).__name__ if p is not None else "none" for p in (p1, p2, p3)
    ]


scenario("least_in_flight_busy", build_lif, script_lif)


# ---- 4. least_in_flight：全空闲时游标轮转 ----
def build_tie():
    cs = [FakeClient("a"), FakeClient("b")]
    return PooledExpertClient(cs), cs


def script_tie(pool, clients, rec):
    for index in range(4):
        pending = rec.submit(pool, tokens=f"t{index}", expert_ids=(index,))
        rec.wait(pool, pending)


scenario("least_in_flight_tie_rotates", build_tie, script_tie)


# ---- 5. 三 worker：候选集合随忙碌状态收缩 ----
def build_three():
    cs = [FakeClient("x"), FakeClient("y"), FakeClient("z")]
    return PooledExpertClient(cs), cs


def script_three(pool, clients, rec):
    px = rec.submit(pool, tokens="tx", expert_ids=(0,))
    py = rec.submit(pool, tokens="ty", expert_ids=(1,))
    pz = rec.submit(pool, tokens="tz", expert_ids=(2,))
    rec.extra["in_flight_mid"] = [enc(pool._in_flight(c)) for c in clients]
    rec.wait(pool, px)
    rec.wait(pool, py)
    rec.extra["in_flight_after_drain"] = [enc(pool._in_flight(c)) for c in clients]


scenario("three_workers_drain", build_three, script_three)


# ---- 6. round_robin ----
def build_rr():
    cs = [FakeClient("a"), FakeClient("b")]
    return PooledExpertClient(cs, strategy="round_robin"), cs


def script_rr(pool, clients, rec):
    for index in range(5):
        rec.submit(pool, tokens=f"t{index}", expert_ids=(index,))


scenario("round_robin_odd", build_rr, script_rr)


# ---- 7. 完整一轮：aggregate totals / per_worker ----
def build_agg():
    cs = [FakeClient("a"), FakeClient("b")]
    return PooledExpertClient(cs), cs


def script_agg(pool, clients, rec):
    for index in range(4):
        rec.wait(pool, rec.submit(pool, tokens=f"t{index}", expert_ids=(index,)))
    rec.extra["metrics_before_close"] = pool_metrics(pool)


scenario("aggregate_and_close", build_agg, script_agg)


# ---- 8. compute_chunk 走 submit + wait ----
def build_compute():
    cs = [FakeClient("a")]
    return PooledExpertClient(cs), cs


def script_compute(pool, clients, rec):
    out = rec.compute(pool, layer_idx=3, expert_ids=(7,), tokens="tk")
    if out is not None:
        rec.extra["out_tokens"] = enc(getattr(out, "tokens", None))
        rec.extra["out_layer"] = enc(getattr(out, "layer", None))
        rec.extra["out_owner"] = enc(owner_index(pool, out))


scenario("compute_chunk", build_compute, script_compute)


# ---- 9. 关闭后再提交 ----
def build_closed_submit():
    cs = [FakeClient("a")]
    return PooledExpertClient(cs), cs


def script_closed_submit(pool, clients, rec):
    pool.close()
    rec.submit(pool)


scenario("submit_after_close", build_closed_submit, script_closed_submit)


# ---- 10. close 幂等 + 单个 client 抛异常被吞 ----
def build_close_twice():
    cs = [CloseRaiseClient("a"), FakeClient("b")]
    return PooledExpertClient(cs), cs


def script_close_twice(pool, clients, rec):
    pool.close()
    pool.close()


scenario("close_idempotent_swallow", build_close_twice, script_close_twice)


# ---- 11. pending 没有 owner -> wait 报错 ----
def build_no_owner():
    cs = [FakeClient("a")]
    return PooledExpertClient(cs), cs


def script_no_owner(pool, clients, rec):
    rec.wait(pool, FakePending(None, 0, "orphan"))


scenario("wait_without_owner", build_no_owner, script_no_owner)


# ---- 12. sealed pending：owner 设不进去 ----
def build_sealed():
    cs = [FakeClient("a", sealed=True)]
    return PooledExpertClient(cs), cs


def script_sealed(pool, clients, rec):
    pending = pool.submit_chunk(0, [1], "ts", [1])
    rec.extra["has_owner"] = hasattr(pending, "owner")
    rec.extra["layer"] = enc(getattr(pending, "layer", None))
    rec.extra["pending_type"] = type(pending).__name__
    rec.wait(pool, pending)
    rec.extra["client_requests"] = enc(clients[0].requests)


scenario("sealed_pending", build_sealed, script_sealed)


# ---- 13. in_flight 来源回退：只有 _active_sends ----
def build_active_only():
    cs = [ActiveOnlyClient("a")]
    return PooledExpertClient(cs), cs


def script_active_only(pool, clients, rec):
    rec.extra["initial"] = enc(pool._in_flight(clients[0]))
    pending = rec.submit(pool)
    rec.extra["after_submit"] = enc(pool._in_flight(clients[0]))
    rec.wait(pool, pending)
    rec.extra["after_wait"] = enc(pool._in_flight(clients[0]))


scenario("inflight_active_sends_fallback", build_active_only, script_active_only)


# ---- 14. in_flight 完全缺失 -> 0 ----
def build_no_inflight():
    cs = [NoInFlightClient("a")]
    return PooledExpertClient(cs), cs


def script_no_inflight(pool, clients, rec):
    rec.extra["in_flight"] = enc(pool._in_flight(clients[0]))
    rec.submit(pool)


scenario("inflight_absent", build_no_inflight, script_no_inflight)


# ---- 15. in_flight 是字符串 "2" -> 2 ----
def build_str_inflight():
    cs = [StrInFlightClient("a")]
    return PooledExpertClient(cs), cs


def script_str_inflight(pool, clients, rec):
    rec.extra["in_flight"] = enc(pool._in_flight(clients[0]))
    rec.submit(pool)


scenario("inflight_str_coerced", build_str_inflight, script_str_inflight)


# ---- 16. in_flight 是 float 2.7 -> 2 ----
def build_float_inflight():
    cs = [FloatInFlightClient("a")]
    return PooledExpertClient(cs), cs


def script_float_inflight(pool, clients, rec):
    rec.extra["in_flight"] = enc(pool._in_flight(clients[0]))
    rec.submit(pool)


scenario("inflight_float_truncated", build_float_inflight, script_float_inflight)


# ---- 17. in_flight 是不可解析字符串 -> 0 ----
def build_bad_str():
    cs = [BadStrInFlightClient("a")]
    return PooledExpertClient(cs), cs


def script_bad_str(pool, clients, rec):
    rec.extra["in_flight"] = enc(pool._in_flight(clients[0]))
    rec.submit(pool)


scenario("inflight_bad_str_zero", build_bad_str, script_bad_str)


# ---- 18. client 没有 metrics 方法 ----
def build_no_metrics():
    cs = [MetricsAbsentClient("a"), FakeClient("b")]
    return PooledExpertClient(cs), cs


def script_no_metrics(pool, clients, rec):
    rec.wait(pool, rec.submit(pool))


scenario("metrics_absent", build_no_metrics, script_no_metrics)


# ---- 19. client.metrics 抛异常 -> metrics_error ----
def build_metrics_raise():
    cs = [MetricsRaiseClient("a")]
    return PooledExpertClient(cs), cs


def script_metrics_raise(pool, clients, rec):
    pass


scenario("metrics_raises", build_metrics_raise, script_metrics_raise)


# ---- 20. 多 worker 累加 totals ----
def build_totals():
    cs = [FakeClient("a"), FakeClient("b"), FakeClient("c")]
    return PooledExpertClient(cs), cs


def script_totals(pool, clients, rec):
    for index in range(3):
        rec.wait(pool, rec.submit(pool, tokens=f"t{index}", expert_ids=(index,)))


scenario("totals_three", build_totals, script_totals)


# ---- 21. metrics 缺键 -> totals 按 0 计 ----
def build_sparse():
    cs = [SparseMetricsClient("s")]
    return PooledExpertClient(cs), cs


def script_sparse(pool, clients, rec):
    rec.wait(pool, rec.submit(pool))


scenario("metrics_sparse_totals", build_sparse, script_sparse)


# ---- 22. 提交堆积后一次排空 ----
def build_stack():
    cs = [FakeClient("a"), FakeClient("b")]
    return PooledExpertClient(cs), cs


def script_stack(pool, clients, rec):
    pendings = []
    for index in range(6):
        pendings.append(rec.submit(pool, tokens=f"t{index}", expert_ids=(index,)))
    rec.extra["in_flight_stacked"] = [enc(pool._in_flight(c)) for c in clients]
    rec.extra["metrics_stacked"] = pool_metrics(pool)
    for pending in pendings:
        rec.wait(pool, pending)
    rec.extra["in_flight_drained"] = [enc(pool._in_flight(c)) for c in clients]


scenario("stack_then_drain", build_stack, script_stack)


# ---- 23. 两个 worker 交替轮转（least_in_flight 的游标跨轮次累积） ----
def build_cursor():
    cs = [FakeClient("a"), FakeClient("b")]
    return PooledExpertClient(cs), cs


def script_cursor(pool, clients, rec):
    for index in range(3):
        rec.submit(pool, expert_ids=(index,))


scenario("least_in_flight_cursor", build_cursor, script_cursor)


# ------------------------------------------------------------------ 输出 --

payload = {"cases": expect}
OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT}  cases={len(expect)}")
for name, body in expect.items():
    if "ctor_error" in body:
        print(f"  {name}: ctor {body['ctor_error']['kind']}")
    elif "script_error" in body:
        print(f"  {name}: SCRIPT ERROR {body['script_error']}")
    else:
        print(f"  {name}: owners={len(body['owners'])} waits={len(body['waits'])} "
              f"errors={len(body['errors'])}")