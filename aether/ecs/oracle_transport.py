"""transport 层的 Python oracle：把 Aether 侧需要对齐的量全部打印出来。

只依赖标准库（本机没有 torch / pytest），因此直接 import transport 会失败
（transport 顶部 import 了 controller，controller 里没有 torch 依赖——但
transport 里的 TorchCollectiveAllToAll 只在 __init__ 内 import）。

用法：
    python oracle_transport.py            # 打印人读的期望值
    python oracle_transport.py --json P   # 把 packet 十六进制写进 P，供 Aether 比对
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys


# ---------------------------------------------------------------- controller
# 这里内联一份 controller 的策略语义（与 deepinfer/ecs/controller.py 一致），
# 避免 import 链把 torch 拖进来。只实现 transport 用到的部分。

def stable_id(layer: int, projection: str, expert_id: int) -> int:
    payload = f"{layer}:{projection}:{expert_id}".encode()
    return int.from_bytes(
        hashlib.blake2b(payload, digest_size=8).digest(), "little"
    )


class MiniController:
    def __init__(self, devices=(0, 1)):
        self.devices = list(devices)
        self.entries = {}          # key -> {"device":..., "heat":...}
        self.device_bytes = {d: 0 for d in self.devices}
        self.metrics = {
            "l1_hits": 0.0, "l2_hits": 0.0, "l3_reads": 0.0,
            "l1_promotions": 0.0, "evictions": 0.0, "chunk_plans": 0.0,
            "cross_device_packets": 0.0, "cross_device_bytes": 0.0,
            "hot_replications": 0.0,
        }
        self.tick = 0

    def touch(self, key: int, *, device: int = 0, nbytes: int = 0, heat_delta: float = 1.0):
        self.tick += 1
        heat = heat_delta
        old = self.entries.get(key)
        if old is not None:
            self.device_bytes[old["device"]] -= old["nbytes"]
            heat = old["heat"] + heat_delta
        self.entries[key] = {"device": device, "nbytes": nbytes,
                            "heat": heat, "last_tick": self.tick}
        self.device_bytes[device] += nbytes

    def heat(self, layer: int, expert_id: int) -> float:
        entry = self.entries.get(stable_id(layer, "route", expert_id))
        return 0.0 if entry is None else entry["heat"]

    def choose_device(self, key: int, *, bytes: int = 0) -> int:  # noqa: A002
        current = self.entries.get(key)
        if current is not None:
            return current["device"]
        return min(self.devices, key=lambda d: self.device_bytes[d])


# ---------------------------------------------------------------- transport
class ExpertPacket:
    __slots__ = ("src_device", "dst_device", "layer", "expert_id",
                 "token_ids", "expert_bytes", "payload")

    def __init__(self, src_device, dst_device, layer, expert_id,
                 token_ids, expert_bytes=0, payload=b""):
        self.src_device = src_device
        self.dst_device = dst_device
        self.layer = layer
        self.expert_id = expert_id
        self.token_ids = tuple(token_ids)
        self.expert_bytes = expert_bytes
        self.payload = payload

    @property
    def token_count(self):
        return len(self.token_ids)

    @property
    def transfer_bytes(self):
        return int(self.expert_bytes) + len(self.payload)


def encode_packet(packet: ExpertPacket) -> bytes:
    header = struct.pack(
        "<iiiqq",
        int(packet.src_device),
        int(packet.dst_device),
        int(packet.layer),
        int(packet.expert_id),
        int(len(packet.token_ids)),
    )
    token_blob = struct.pack(f"<{len(packet.token_ids)}q", *packet.token_ids)
    return header + token_blob + packet.payload


def decode_packet(data: bytes, *, expert_bytes: int = 0) -> ExpertPacket:
    if len(data) < 28:
        raise ValueError("packet is too short")
    src, dst, layer, expert_id, count = struct.unpack_from("<iiiqq", data, 0)
    offset = 28
    token_ids = struct.unpack_from(f"<{count}q", data, offset)
    offset += 8 * count
    return ExpertPacket(src, dst, layer, expert_id, token_ids,
                        expert_bytes, data[offset:])


class DeviceLoad:
    __slots__ = ("queue_depth", "kv_used_ratio", "inflight_bytes", "healthy")

    def __init__(self):
        self.queue_depth = 0.0
        self.kv_used_ratio = 0.0
        self.inflight_bytes = 0
        self.healthy = True


class ECSLoadBalancer:
    def __init__(self, devices):
        self.devices = tuple(int(d) for d in devices)
        self.states = {d: DeviceLoad() for d in self.devices}

    def choose(self, *, expert_bytes, preferred_device=None):
        candidates = [d for d in self.devices if self.states[d].healthy] or list(self.devices)

        def score(device):
            state = self.states[device]
            penalty = (0.0 if preferred_device is None or preferred_device == device
                       else max(1.0, expert_bytes / 1_000_000.0))
            return (state.queue_depth + state.kv_used_ratio * 8.0
                    + state.inflight_bytes / 1_000_000_000.0 + penalty, device)

        return min(candidates, key=score)


class ECSRouter:
    def __init__(self, controller, *, devices=None, replicate_hot=True,
                 hot_threshold=8.0):
        self.controller = controller
        self.devices = tuple(devices or controller.devices)
        self.replicate_hot = bool(replicate_hot)
        self.hot_threshold = float(hot_threshold)
        self.load_balancer = ECSLoadBalancer(self.devices)

    def plan(self, layer, assignments, *, expert_bytes=0, src_device=0,
             queue_depths=None, kv_pressure=None):
        lb = self.load_balancer
        for device, depth in (queue_depths or {}).items():
            lb.states[device].queue_depth = float(depth)
        for device, pressure in (kv_pressure or {}).items():
            lb.states[device].kv_used_ratio = float(pressure)

        loads = {d: 0 for d in self.devices}
        packets = []
        assigned = {}
        hot_copies = 0
        for expert_id in sorted(assignments):
            token_ids = tuple(int(t) for t in assignments[expert_id])
            if not token_ids:
                continue
            key = stable_id(layer, "route", int(expert_id))
            preferred = self.controller.choose_device(key, bytes=expert_bytes)
            heat = self.controller.heat(layer, expert_id)
            if self.replicate_hot and heat >= self.hot_threshold and len(self.devices) > 1:
                targets = sorted(
                    self.devices,
                    key=lambda d: (
                        lb.states[d].queue_depth + lb.states[d].kv_used_ratio * 8.0
                        + loads[d] / 1_000_000.0, d),
                )[:2]
                split = max(1, len(token_ids) // len(targets))
                shards = [token_ids[i:i + split] for i in range(0, len(token_ids), split)]
                for target, shard in zip(targets, shards, strict=False):
                    if not shard:
                        continue
                    packets.append(ExpertPacket(src_device, target, layer,
                                                expert_id, shard, expert_bytes))
                    loads[target] += max(0, expert_bytes)
                assigned[expert_id] = targets[0]
                hot_copies += max(0, len(shards) - 1)
                self.controller.metrics["hot_replications"] += 1.0
                continue

            dst = lb.choose(expert_bytes=expert_bytes, preferred_device=preferred)
            loads[dst] += max(0, expert_bytes)
            assigned[expert_id] = dst
            packets.append(ExpertPacket(src_device, dst, layer, expert_id,
                                        token_ids, expert_bytes))

        cross = [p for p in packets if p.src_device != p.dst_device]
        plan = {
            "packets": packets,
            "assigned_experts": assigned,
            "cross_device_packets": len(cross),
            "cross_device_bytes": sum(p.transfer_bytes for p in cross),
            "hot_replications": hot_copies,
            "queue_depths": {d: float(lb.states[d].queue_depth) for d in self.devices},
        }
        self.controller.metrics["cross_device_packets"] += float(len(cross))
        self.controller.metrics["cross_device_bytes"] += float(plan["cross_device_bytes"])
        return plan


# ---------------------------------------------------------------- 场景 1
def scenario_router_roundtrip():
    """tests/ecs/test_ecs.py::test_ecs_router_transport_and_packet_roundtrip"""
    c = MiniController(devices=(0, 1))
    c.touch(stable_id(2, "route", 7), device=1, nbytes=32)
    router = ECSRouter(c, devices=(0, 1), replicate_hot=False)
    plan = router.plan(2, {7: [10, 11], 8: [12]},
                       expert_bytes=32, src_device=0)
    print("== scenario 1: router + roundtrip ==")
    print("assigned_experts      =", plan["assigned_experts"])
    print("len(packets)          =", len(plan["packets"]))
    print("cross_device_packets  =", plan["cross_device_packets"])
    print("cross_device_bytes    =", plan["cross_device_bytes"])
    for i, p in enumerate(plan["packets"]):
        print(f"  packet[{i}] dst={p.dst_device} expert={p.expert_id} "
              f"tokens={list(p.token_ids)}")
        print(f"    hex = {encode_packet(p).hex()}")
    rt = decode_packet(encode_packet(plan["packets"][0]))
    print("roundtrip token_ids   =", list(rt.token_ids))
    return plan


# ---------------------------------------------------------------- 场景 2
def scenario_hot_replication():
    """tests/ecs/test_ecs.py::test_ecs_evictor_callback_and_queue_balancing（后半）"""
    c = MiniController(devices=(0, 1))
    c.touch(stable_id(2, "route", 7), device=0, heat_delta=20)
    router = ECSRouter(c, devices=(0, 1), replicate_hot=True, hot_threshold=8)
    plan = router.plan(2, {7: [1, 2, 3, 4], 8: [5]},
                       expert_bytes=100, queue_depths={0: 10.0, 1: 0.0})
    print()
    print("== scenario 2: hot replication ==")
    print("hot_replications      =", plan["hot_replications"])
    print("assigned_experts      =", plan["assigned_experts"])
    print("len(packets)          =", len(plan["packets"]))
    print("cross_device_packets  =", plan["cross_device_packets"])
    print("cross_device_bytes    =", plan["cross_device_bytes"])
    print("metrics.hot_replications =", c.metrics["hot_replications"])
    for i, p in enumerate(plan["packets"]):
        print(f"  packet[{i}] src={p.src_device} dst={p.dst_device} "
              f"expert={p.expert_id} tokens={list(p.token_ids)} "
              f"tb={p.transfer_bytes}")
        print(f"    hex = {encode_packet(p).hex()}")
    return plan


# ---------------------------------------------------------------- 场景 3
class SimulatedAllToAll:
    def __init__(self, devices, failed_devices=()):
        self.devices = tuple(int(d) for d in devices)
        self.failed_devices = {int(d) for d in failed_devices}
        self.received = {d: [] for d in self.devices}

    def exchange(self, outbound):
        self.received = {d: [] for d in self.devices}
        for source in self.devices:
            for packet in outbound.get(source, []):
                if packet.dst_device not in self.received:
                    raise ValueError(f"unknown destination device {packet.dst_device}")
                if packet.dst_device in self.failed_devices:
                    raise WorkerFailure(packet.dst_device)
                self.received[packet.dst_device].append(packet)
        return self.received


class WorkerFailure(RuntimeError):
    def __init__(self, device):
        self.device = int(device)
        super().__init__(f"ECS worker device {self.device} failed")


def scenario_resilient():
    """tests/ecs/test_ecs.py::test_resilient_all_to_all_reroutes_failed_worker"""
    c = MiniController(devices=(0, 1))
    c.touch(stable_id(1, "route", 3), device=1, nbytes=16)
    router = ECSRouter(c, devices=(0, 1), replicate_hot=False)
    plan = router.plan(1, {3: [1, 2]}, expert_bytes=16, src_device=0)
    print()
    print("== scenario 3: resilient reroute ==")
    print("plan.packets          =", [(p.src_device, p.dst_device, list(p.token_ids))
                                       for p in plan["packets"]])
    print("plan.cross_device_packets =", plan["cross_device_packets"])

    backend = SimulatedAllToAll((0, 1), failed_devices=(1,))
    metrics = {"retries": 0, "failovers": 0, "failed_packets": 0}
    fallback = 0
    max_retries = max(1, 2)
    current = {s: list(ps) for s, ps in {0: plan["packets"], 1: []}.items()}
    failed = set()
    last_error = None
    inbox = None
    for _ in range(max_retries):
        try:
            inbox = backend.exchange(current)
            break
        except WorkerFailure as exc:
            last_error = exc
            failed.add(exc.device)
            metrics["retries"] += 1
            rerouted = 0
            for source, packets in list(current.items()):
                updated = []
                for packet in packets:
                    if packet.dst_device in failed:
                        if packet.dst_device == fallback:
                            continue
                        updated.append(ExpertPacket(
                            packet.src_device, fallback, packet.layer,
                            packet.expert_id, packet.token_ids,
                            packet.expert_bytes, packet.payload))
                        rerouted += 1
                    else:
                        updated.append(packet)
                current[source] = updated
            metrics["failed_packets"] += rerouted
            metrics["failovers"] += 1 if rerouted else 0
            if not rerouted:
                raise
    if inbox is None:
        raise last_error
    print("retries               =", metrics["retries"])
    print("failovers             =", metrics["failovers"])
    print("failed_packets        =", metrics["failed_packets"])
    print("inbox[0] dsts         =", [p.dst_device for p in inbox[0]])
    print("inbox[1] count        =", len(inbox[1]))


# ---------------------------------------------------------------- 场景 4
def scenario_load_balancer():
    print()
    print("== scenario 4: load balancer scores ==")
    # 4a. 完全空闲：元组第二项（device）打破平局，取小者。
    lb = ECSLoadBalancer((0, 1))
    print("idle, preferred=None      ->", lb.choose(expert_bytes=100))
    # 4b. 指向 dev1：dev0 承担 max(1.0, 100/1e6)=1.0 的偏好惩罚。
    print("idle, preferred=1         ->", lb.choose(expert_bytes=100, preferred_device=1))
    # 4c. 偏好惩罚随 expert_bytes 增长：dev0 的惩罚 = bytes/1MB，
    #     当它能压过 dev1 的 KV 压力时仍会回到 dev0。
    lb.states[1].kv_used_ratio = 0.05
    print("kv1=0.05, pref=1, b=100    ->", lb.choose(expert_bytes=100, preferred_device=1))
    print("kv1=0.05, pref=1, b=2MB    ->", lb.choose(expert_bytes=2_000_000, preferred_device=1))
    # 4d. 健康标记把设备踢出候选集。
    lb.states[1].healthy = False
    print("dev1 unhealthy            ->", lb.choose(expert_bytes=100))
    # 4e. 全场不健康时回退到完整设备列表（Python 的 `or list(self.devices)`）。
    lb2 = ECSLoadBalancer((0, 1))
    lb2.states[0].healthy = False
    lb2.states[1].healthy = False
    lb2.states[1].queue_depth = 99.0
    print("all unhealthy, q1=99      ->", lb2.choose(expert_bytes=0))
    # 4f. inflight_bytes 的权重是 1/1e9，4GB 相当于 4 个队列长度。
    lb3 = ECSLoadBalancer((0, 1))
    lb3.states[0].inflight_bytes = 4_000_000_000
    lb3.states[1].queue_depth = 1.0
    print("dev0 inflight=4GB, q1=1   ->", lb3.choose(expert_bytes=0))
    # 4g. queue_depth 压过一切。
    lb3.states[1].queue_depth = 5.0
    print("dev0 4GB, q1=5            ->", lb3.choose(expert_bytes=0))


# ---------------------------------------------------------------- 场景 5
def scenario_packet_edges():
    print()
    print("== scenario 5: packet edge cases ==")
    p = ExpertPacket(0, 0, 0, 0, [], 0, b"")
    enc = encode_packet(p)
    print("empty tokens len      =", len(enc))
    print("empty tokens hex      =", enc.hex())
    print("empty decode count    =", len(decode_packet(enc).token_ids))

    p2 = ExpertPacket(-1, 3, -2, 1_000_000, [-1, -2, 0, 2**62], 7, b"\x00\xff\x10")
    enc2 = encode_packet(p2)
    print("neg/edge len          =", len(enc2))
    print("neg/edge hex          =", enc2.hex())
    rt2 = decode_packet(enc2, expert_bytes=7)
    print("neg/edge roundtrip    =", list(rt2.token_ids), rt2.expert_bytes,
          rt2.payload.hex(), rt2.transfer_bytes)

    try:
        decode_packet(b"\x00" * 27)
    except ValueError as exc:
        print("short packet          =", exc)


# ---------------------------------------------------------------- main
def main() -> int:
    scenario_router_roundtrip()
    scenario_hot_replication()
    scenario_resilient()
    scenario_load_balancer()
    scenario_packet_edges()

    if "--json" in sys.argv:
        index = sys.argv.index("--json")
        out_path = sys.argv[index + 1]
        c = MiniController(devices=(0, 1))
        c.touch(stable_id(2, "route", 7), device=1, nbytes=32)
        router = ECSRouter(c, devices=(0, 1), replicate_hot=False)
        plan = router.plan(2, {7: [10, 11], 8: [12]}, expert_bytes=32, src_device=0)
        payload = {
            "packets": [encode_packet(p).hex() for p in plan["packets"]],
            "hot": [],
        }
        c2 = MiniController(devices=(0, 1))
        c2.touch(stable_id(2, "route", 7), device=0, heat_delta=20)
        r2 = ECSRouter(c2, devices=(0, 1), replicate_hot=True, hot_threshold=8)
        p2 = r2.plan(2, {7: [1, 2, 3, 4], 8: [5]}, expert_bytes=100,
                     queue_depths={0: 10.0, 1: 0.0})
        payload["hot"] = [encode_packet(p).hex() for p in p2["packets"]]
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print()
        print("wrote", os.path.abspath(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())