"""controller.py 的逐条决策基准（不需要 torch / typing_extensions）。

做法：**直接 exec 真实的 controller.py 源码**，只把那行

    from deepinfer.ecs.core import ECSCore, available as _core_available

替换成「注入我们的直译核 + 让 available() 恒返回 True」。这样跑出来的语义与
仓库里的 controller.py 逐字一致——不是手抄的近似实现——同时绕开了
`deepinfer/__init__.py` → attrdict → typing_extensions 的导入链（controller.py
本身一个 torch 符号都不用，它只做记账）。

于是本脚本能同时产出**两条轨迹**：

* `use_cpp=False` → controller.py 的纯 Python 回退路径（本机现实可达的那条，
  因为没装 g++/clang++）；
* `use_cpp=True`  → controller.py 的「有核」路径，核用 ecs_core.cpp 的直译
  （见 oracle_ecs_core.py）。

这两条路径的淘汰结果并不总是相同，差异是**原实现固有的**，不应被抹平：

1. tick 推进：`evict()` 里只有「有核」分支才调 `self._next_tick()`，回退分支不调。
   因此同一串操作走两条路径时，内部的 tick 值会分叉，进而影响
   `heat - age*1e-9` 这一项的取值。
2. 破平规则：回退分支是 `min(key=(heat, last_tick, key))`，第三破平项是 key；
   核分支是「score 最小，score 相等取 age 最大」，**没有 key 破平**，并列时
   结果取决于遍历序。本脚本刻意构造不产生这种并列的用例，两侧才可比。

输出：expected_controller.json
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

CONTROLLER_SRC = Path(__file__).resolve().parents[2] / "deepinfer" / "ecs" / "controller.py"

# 这些从 oracle_ecs_core 直接复用：那是 ecs_core.cpp 的逐行直译。
from oracle_ecs_core import ECSCore as _CoreImpl  # noqa: E402


class CoreFacade(_CoreImpl):
    """补上 core.py 门面独有的 `plan_chunks`（C++ 侧只导出 `ecs_plan_chunks`）。

    core.py 的 plan_chunks 比裸 C 函数多三件事：长度不等抛 ValueError、
    count==0 直接返回 []、返回码 <0 抛 RuntimeError。这里按同一语义补齐，
    使 controller.py 的 `self._core.plan_chunks(...)` 调用点零改动可用。
    """

    def plan_chunks(self, expert_ids, counts, *, max_experts, max_tokens):
        if len(expert_ids) != len(counts):
            raise ValueError("expert_ids and counts must have equal length")
        if len(expert_ids) == 0:
            return []
        code, chunks = self.plan_chunks_code(
            [int(v) for v in expert_ids],
            [int(v) for v in counts],
            int(max_experts),
            int(max_tokens),
        )
        if code < 0:
            raise RuntimeError("C++ ECS chunk planner failed")
        return chunks


def bits(x: float) -> str:
    return struct.pack("<d", float(x)).hex()


def load_controller_module():
    """exec controller.py，注入可用策略核。

    必须把模块登记进 `sys.modules`：`controller.py` 用 `@dataclass(slots=True)`
    声明 Placement，而 dataclasses 在解析注解时会 `sys.modules.get(cls.__module__)
    .__dict__`——模块没登记就会拿到 None 直接 AttributeError。
    """
    import sys
    import types

    source = CONTROLLER_SRC.read_text(encoding="utf-8")
    needle = "from deepinfer.ecs.core import ECSCore, available as _core_available"
    if needle not in source:
        raise RuntimeError(f"controller.py 里找不到预期 import：{needle}")
    source = source.replace(needle, "_core_available = lambda: True  # 注入：Aether 直译核恒可用")
    module = types.ModuleType("controller_under_test")
    module.__file__ = str(CONTROLLER_SRC)
    sys.modules[module.__name__] = module
    exec(compile(source, str(CONTROLLER_SRC), "exec"), module.__dict__)
    module.ECSCore = CoreFacade
    return module


def placement_hex(placement):
    if placement is None:
        return None
    return {
        "tier": int(placement.tier),
        "device": placement.device,
        "bytes": placement.bytes,
        "heat_bits": bits(placement.heat),
        "last_tick": placement.last_tick,
    }


def canonical(event: dict) -> str:
    """把一个事件压成一行规范文本，供 Aether 侧逐行对拍。

    刻意把所有浮点换成 double 位模式 hex（`heat_bits`），整数一律十进制，
    布尔一律 true/false —— 这样两侧都不依赖各自语言的数值呈现习惯。

    `backend` 一行写成语义标签 `core` / `inline` 而不是 "cpp" / "python"：
    Python 版的实际值是 "cpp"（它跑的是 C++ 共享库），Aether 版是 "aether"
    （策略核编译期已链进二进制）。两者是同一件事——「有策略核」，所以在这一
    层只比语义，不和字符串表示较真。
    """
    kind = event["kind"]
    if kind == "backend":
        return f"backend|{'core' if event['value'] != 'python' else 'inline'}"
    if kind == "place":
        return (
            f"place|key={event['key']}|tier={event['tier']}|bytes={event['bytes']}"
            f"|heat={bits(event['heat'])}|result={str(event['result']).lower()}"
        )
    if kind == "lookup":
        value = event["value"]
        if value is None:
            return f"lookup|key={event['key']}|null"
        return (
            f"lookup|key={event['key']}|tier={value['tier']}|device={value['device']}"
            f"|bytes={value['bytes']}|heat={value['heat_bits']}"
            f"|last_tick={value['last_tick']}"
        )
    if kind == "metric":
        return f"metric|{event['name']}={float(event['value'])}"
    if kind == "evicted":
        return "evicted|" + ",".join(str(v) for v in event["value"])
    if kind == "tier_bytes":
        return f"tier_bytes|l1={event['l1']}|l2={event['l2']}"
    if kind == "evict":
        return (
            f"evict|tier={event['tier']}|device={event['device']}"
            f"|required={event.get('required', 0)}"
            f"|result={str(event['result']).lower()}"
        )
    if kind == "plan_chunks":
        items = ", ".join(f"({s}, {n})" for s, n in event["value"])
        return f"plan_chunks|{event['tag']}|[{items}]"
    if kind in ("heat", "restored_heat"):
        return f"{kind}|" + ",".join(bits(v) for v in event["value"])
    if kind in ("cold", "restored_snapshot_entries", "snapshot_entries", "snapshot_tick",
                "choose_device"):
        items = event["value"]
        if isinstance(items, list):
            return f"{kind}|" + ",".join(str(v) for v in items)
        return f"{kind}|{items}"
    if kind in ("restored_metric", "restored_metric2"):
        return f"{kind}|{event['name']}={float(event['value'])}"
    if kind == "load_profile":
        return f"load_profile|{str(event['result']).lower()}"
    if kind == "restored_evict":
        return f"restored_evict|tier={event['tier']}|result={str(event['result']).lower()}"
    raise RuntimeError(f"未覆盖的事件类型：{kind}")


def run_trace(mod, *, use_cpp: bool) -> dict:
    """在给定后端上重放一条确定性的长序列，记录每一步的可观测决策。"""
    ECSController = mod.ECSController
    Tier = mod.Tier
    ExpertKey = mod.ExpertKey

    events: list[dict] = []
    evicted: list[int] = []

    def rec(kind: str, **fields):
        item = {"kind": kind}
        item.update(fields)
        events.append(item)

    c = ECSController(l1_capacity_bytes=100, l2_capacity_bytes=200, use_cpp=use_cpp)
    rec("backend", value=c.backend)

    def on_evict(key: int):
        evicted.append(int(key))

    c.register_evictor(Tier.L1, on_evict)
    c.register_evictor(Tier.L2, on_evict)

    # --- 1) L1 超容：60+60 > 100 → 必须淘汰一次（heat 高者存活）---
    hot = ExpertKey(1, "gate", 1)
    cold = ExpertKey(1, "gate", 2)
    rec("place", key=int(hot.stable_id), tier=0, bytes=60, heat=10.0,
        result=c.place(hot, tier=Tier.L1, bytes=60, heat_delta=10.0))
    rec("place", key=int(cold.stable_id), tier=0, bytes=60, heat=1.0,
        result=c.place(cold, tier=Tier.L1, bytes=60, heat_delta=1.0))
    rec("lookup", key=int(hot.stable_id), value=placement_hex(c.lookup(hot)))
    rec("lookup", key=int(cold.stable_id), value=placement_hex(c.lookup(cold)))
    rec("metric", name="evictions", value=c.metrics["evictions"])
    rec("evicted", value=list(evicted))

    # --- 2) L2 多条目、heat 递增，制造 heat 主导的淘汰序 ---
    l2_keys = []
    for expert_id, heat in [(10, 5.0), (11, 2.0), (12, 9.0), (13, 1.0)]:
        k = ExpertKey(2, "down", expert_id)
        l2_keys.append(int(k.stable_id))
        rec("place", key=int(k.stable_id), tier=1, bytes=80, heat=heat,
            result=c.place(k, tier=Tier.L2, bytes=80, heat_delta=heat))
    rec("metric", name="evictions", value=c.metrics["evictions"])
    for k in l2_keys:
        rec("lookup", key=k, value=placement_hex(c.lookup(k)))

    # --- 3) 再 touch 已存在的条目：heat 累加、放置字节改账 ---
    k10 = ExpertKey(2, "down", 10)
    rec("place", key=int(k10.stable_id), tier=1, bytes=40, heat=20.0,
        result=c.place(k10, tier=Tier.L2, bytes=40, heat_delta=20.0))
    rec("lookup", key=int(k10.stable_id), value=placement_hex(c.lookup(k10)))
    rec("tier_bytes", l1=c.snapshot()["tier_bytes"]["L1"], l2=c.snapshot()["tier_bytes"]["L2"])

    # --- 4) 显式 evict（device 过滤、required_bytes 空操作）---
    rec("evict", tier=1, device=-1, result=c.evict(tier=Tier.L2, device=-1))
    rec("evict", tier=1, device=1, result=c.evict(tier=Tier.L2, device=1))
    rec("evict", tier=1, device=-1, required=1000, result=c.evict(
        tier=Tier.L2, device=-1, required_bytes=1000))
    rec("metric", name="evictions", value=c.metrics["evictions"])
    for k in l2_keys:
        rec("lookup", key=k, value=placement_hex(c.lookup(k)))

    # --- 5) 空 tier 上 evict 必须返回 False ---
    rec("evict", tier=1, device=99, result=c.evict(tier=Tier.L2, device=99))

    # --- 6) plan_chunks：常规 / 单条超预算 / 空 / max_experts=1 ---
    for tag, ids, counts, me, mt in [
        ("normal", [1, 2, 3], [4, 4, 4], 2, 8),
        ("single_over", [7], [1000], 8, 16),
        ("empty", [], [], 8, 64),
        ("one_each", [1, 2, 3, 4], [1, 1, 1, 1], 1, 64),
        ("zeros", [1, 2, 3], [0, 0, 0], 8, 16),
        ("negatives", [1, 2], [-5, 3], 8, 16),
        ("exact_fit", [1, 2], [4, 4], 8, 8),
    ]:
        chunks = c.plan_chunks(ids, counts, max_experts=me, max_tokens=mt)
        rec("plan_chunks", tag=tag, value=[[int(s), int(n)] for s, n in chunks])
    rec("metric", name="chunk_plans", value=c.metrics["chunk_plans"])

    # --- 7) observe_routes / heat / choose_cold_experts ---
    c.observe_routes(5, [1, 2, 3], [10, 1, 5])
    rec("heat", value=[c.heat(5, e) for e in (1, 2, 3)])
    rec("cold", value=sorted(int(v) for v in c.choose_cold_experts(5, [1, 2, 3], count=2)))

    # --- 8) choose_device：挑设备字节数最小者 ---
    rec("choose_device", value=int(c.choose_device(ExpertKey(9, "gate", 1))))

    # --- 9) profile 往返（heat_only=False，连放置一起恢复）---
    profile = Path("E:/Temp/13567/ae-ecs-test/controller_profile.json")
    profile.parent.mkdir(parents=True, exist_ok=True)
    c.save_profile(profile)
    restored = ECSController(l1_capacity_bytes=100, l2_capacity_bytes=200, use_cpp=use_cpp)
    rec("load_profile", result=restored.load_profile(profile, heat_only=False))
    rec("restored_heat", value=[restored.heat(5, e) for e in (1, 2, 3)])
    rec("restored_snapshot_entries", value=restored.snapshot()["entries"])
    rec("restored_metric", name="evictions", value=restored.metrics["evictions"])

    # 恢复后 evict 一次，确认重建的条目能被核正确找回
    rec("restored_evict", tier=0, result=restored.evict(tier=Tier.L1))
    rec("restored_metric2", name="evictions", value=restored.metrics["evictions"])

    rec("snapshot_entries", value=c.snapshot()["entries"])
    rec("snapshot_tick", value=c.snapshot()["tick"])
    return {"use_cpp": use_cpp, "events": events}


def build_expected() -> dict:
    mod = load_controller_module()
    fallback = run_trace(mod, use_cpp=False)
    cored = run_trace(mod, use_cpp=True)
    return {
        "fallback": fallback,
        "cored": cored,
        "fallback_lines": [canonical(e) for e in fallback["events"]],
        "cored_lines": [canonical(e) for e in cored["events"]],
    }


def main() -> None:
    data = build_expected()
    out = Path(__file__).with_name("expected_controller.json")
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    fb = data["fallback_lines"]
    cd = data["cored_lines"]
    print(f"events: fallback={len(fb)} cored={len(cd)}")
    diff = [(i, a, b) for i, (a, b) in enumerate(zip(fb, cd)) if a != b]
    print(f"divergent lines (原实现固有行为差异): {len(diff)}")
    for i, a, b in diff:
        print(f"  [{i}] fallback={a}")
        print(f"      cored   ={b}")
    # 淘汰决策单独汇总：这是 P0 唯一不可让步的指标。
    decisions = [(a, b) for a, b in zip(fb, cd) if a.startswith(("evict", "evicted"))]
    same = all(a == b for a, b in decisions)
    print(f"evict decisions: {len(decisions)} matched={same}")


if __name__ == "__main__":
    main()