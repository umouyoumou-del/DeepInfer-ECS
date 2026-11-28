"""ecs_core.cpp 的对照基准（纯标准库）。

本机没有 g++/clang++，无法编译原版 `.dll`，因此这里把 `ecs_core.cpp` **逐行**
转写成 Python：同一套字段、同一套返回码、同一套 `heat - age*1e-9` 打分。
这样得到的期望值与 C++ 的确定性数学完全一致（IEEE double 运算相同），
再让 Aether 的 `ecs_core.ae` 重放同一串操作做对拍。

浮点比较采用「double 位模式 hex」而非十进制串，避免 `str(10.0)` 在两侧
呈现不一致（Python `'10.0'`、某些运行时 `'10'`）。`bits(x)` 直接把 8 字节小端
double 打成 16 位十六进制，与 Aether 的 `binpack.hex_of(binpack.pack("<d",[x]))`
逐位相同。

输出：expected_ecs_core.json
    {"scenarios": {tag: result_dict, ...}}
其中 result_dict 的叶子只有 int / str（字符串都是 hex 或纯文本），可安全经
json 往返。
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

MAX_ENTRIES = 65536


def bits(x: float) -> str:
    return struct.pack("<d", float(x)).hex()


class EcsEntry:
    __slots__ = ("key", "tier", "device", "nbytes", "heat", "last_tick", "pinned")

    def __init__(self, key, tier, device, nbytes, heat, last_tick, pinned):
        self.key = key
        self.tier = tier
        self.device = device
        self.nbytes = nbytes
        self.heat = heat
        self.last_tick = last_tick
        self.pinned = pinned


class ECSCore:
    """ecs_core.cpp 的直译。遍历顺序固定为插入序（见 .ae 文件头说明）。"""

    def __init__(self):
        self.entries: dict[int, EcsEntry] = {}
        self.order: list[int] = []

    def reset(self):
        self.entries.clear()
        self.order.clear()

    def touch(self, key, tier, device, nbytes, tick, heat_delta) -> int:
        ent = self.entries.get(key)
        if ent is None:
            if len(self.entries) >= MAX_ENTRIES:
                return -2
            self.entries[key] = EcsEntry(key, tier, device, nbytes, heat_delta, tick, 0)
            self.order.append(key)
            return 0
        ent.tier = tier
        ent.device = device
        ent.nbytes = nbytes
        ent.heat = max(0.0, ent.heat + heat_delta)
        ent.last_tick = tick
        return 0

    def set_tier(self, key, tier, device) -> int:
        ent = self.entries.get(key)
        if ent is None:
            return -1
        ent.tier = tier
        ent.device = device
        return 0

    def remove(self, key) -> int:
        if key not in self.entries:
            return -1
        del self.entries[key]
        self.order = [k for k in self.order if k != key]
        return 0

    @staticmethod
    def _score(ent: EcsEntry, tick) -> float:
        age = float(tick - ent.last_tick) if tick >= ent.last_tick else 0.0
        return ent.heat - age * 1.0e-9

    def choose_victim(self, tier, device, required_bytes, tick):
        victim = None
        victim_score = 0.0
        victim_age = 0
        for key in self.order:
            ent = self.entries.get(key)
            if ent is None:
                continue
            if ent.pinned:
                continue
            if tier >= 0 and ent.tier != tier:
                continue
            if device >= 0 and ent.device != device:
                continue
            score = self._score(ent, tick)
            age = (tick - ent.last_tick) if tick >= ent.last_tick else 0
            if victim is None or score < victim_score or (
                score == victim_score and age > victim_age
            ):
                victim = ent
                victim_score = score
                victim_age = age
        return None if victim is None else victim.key

    def lookup(self, key):
        ent = self.entries.get(key)
        if ent is None:
            return None
        return (ent.tier, ent.device, ent.nbytes, ent.heat, ent.last_tick)

    def entry_count(self) -> int:
        return len(self.entries)

    def plan_chunks_code(self, expert_ids, counts, max_experts, max_tokens):
        count = len(expert_ids)
        if count < 0 or max_experts < 1 or max_tokens < 1 or count + 1 < 1:
            return (-1, [])
        chunks = []
        start = 0
        while start < count:
            end = start
            tokens = 0
            while end < count and end - start < max_experts:
                nxt = counts[end] if counts[end] > 0 else 0
                if end > start and tokens + nxt > max_tokens:
                    break
                tokens += nxt
                end += 1
            if end == start:
                end += 1
            chunks.append((start, end - start))
            start = end
        return (len(chunks), chunks)


def lookup_hex(core: ECSCore, key):
    got = core.lookup(key)
    if got is None:
        return None
    tier, device, nbytes, heat, last_tick = got
    return {"tier": tier, "device": device, "bytes": nbytes,
            "heat_bits": bits(heat), "last_tick": last_tick}


def build_expected() -> dict:
    scenarios: dict[str, dict] = {}

    # 1) 新建 / 查找 / 计数
    c = ECSCore()
    c.reset()
    c.touch(1, 0, 0, 100, 10, 5.0)
    c.touch(2, 1, 1, 200, 11, 3.0)
    scenarios["basic_new_lookup"] = {
        "touch1": 0,
        "touch2": 0,
        "count": c.entry_count(),
        "lookup1": lookup_hex(c, 1),
        "lookup2": lookup_hex(c, 2),
        "lookup_missing": lookup_hex(c, 99),
    }

    # 2) 已存在条目 heat 累加并截断到 0
    c = ECSCore()
    c.touch(5, 0, 0, 10, 1, 2.0)          # heat=2.0
    c.touch(5, 0, 0, 10, 2, 3.5)          # heat=5.5
    c.touch(5, 0, 0, 10, 3, -10.0)        # 5.5-10 = -4.5 → clamp 0.0
    c.touch(5, 0, 0, 10, 4, 1.25)         # 0+1.25 = 1.25
    scenarios["existing_heat_clamp"] = {
        "count": c.entry_count(),
        "lookup": lookup_hex(c, 5),
    }

    # 3) 新建时负 heat 不截断（与 C++ 首建直接取 heat_delta 一致）
    c = ECSCore()
    c.touch(7, 2, 0, 0, 1, -3.5)
    scenarios["new_negative_heat"] = {
        "lookup": lookup_hex(c, 7),
    }

    # 4) set_tier：命中 / 未命中
    c = ECSCore()
    c.touch(8, 0, 0, 5, 1, 1.0)
    hit = c.set_tier(8, 2, 3)
    miss = c.set_tier(1234, 1, 1)
    scenarios["set_tier"] = {
        "hit": hit,
        "miss": miss,
        "lookup": lookup_hex(c, 8),
    }

    # 5) remove：命中 / 未命中 / 删除后计数
    c = ECSCore()
    c.touch(9, 0, 0, 5, 1, 1.0)
    c.touch(10, 0, 0, 5, 2, 1.0)
    rm_hit = c.remove(9)
    rm_miss = c.remove(9)
    scenarios["remove"] = {
        "hit": rm_hit,
        "miss": rm_miss,
        "count": c.entry_count(),
        "lookup9": lookup_hex(c, 9),
        "lookup10": lookup_hex(c, 10),
    }

    # 6) choose_victim：heat 主导（coldest 优先）
    c = ECSCore()
    c.touch(1, 0, 0, 10, 1, 10.0)
    c.touch(2, 0, 0, 10, 2, 1.0)     # 最冷
    c.touch(3, 0, 0, 10, 3, 5.0)
    scenarios["victim_by_heat"] = {"victim": c.choose_victim(0, -1, 0, 100)}

    # 7) choose_victim：heat 相等时 age 更大者（更旧）被淘汰
    c = ECSCore()
    c.touch(1, 0, 0, 10, 10, 4.0)    # last_tick=10
    c.touch(2, 0, 0, 10, 50, 4.0)    # last_tick=50，较新
    # tick=100：age1=90, age2=50，score1 < score2 → 选 1
    scenarios["victim_by_age"] = {"victim": c.choose_victim(0, -1, 0, 100)}

    # 8) choose_victim：tier / device / pinned 过滤
    c = ECSCore()
    c.touch(1, 0, 0, 10, 1, 1.0)
    c.touch(2, 0, 1, 10, 2, 1.0)
    c.touch(3, 1, 0, 10, 3, 1.0)
    c.entries[3].pinned = 1   # 手动 pin（C++ 里 pinned 由别处维护）
    scenarios["victim_filters"] = {
        "tier0_device0": c.choose_victim(0, 0, 0, 100),
        "tier0_any": c.choose_victim(0, -1, 0, 100),
        "tier1_pinned_only": c.choose_victim(1, -1, 0, 100),
        "device1": c.choose_victim(-1, 1, 0, 100),
        "no_match": c.choose_victim(9, 9, 0, 100),
    }

    # 9) choose_victim：空表
    c = ECSCore()
    scenarios["victim_empty"] = {"victim": c.choose_victim(-1, -1, 0, 0)}

    # 10) choose_victim：required_bytes 不参与过滤（C++ 空操作）
    c = ECSCore()
    c.touch(1, 0, 0, 999, 1, 2.0)
    c.touch(2, 0, 0, 5, 2, 1.0)      # 更冷，尽管超 required_bytes 也要被选
    scenarios["victim_required_bytes_ignored"] = {
        "victim": c.choose_victim(0, -1, 10, 100),
    }

    # 11) plan_chunks：正常 / 边界 / 非法
    c = ECSCore()
    scenarios["plan_chunks"] = {
        "normal": c.plan_chunks_code([1, 2, 3], [4, 4, 4], 2, 8),
        "single_over_budget": c.plan_chunks_code([7], [1000], 8, 16),
        "zero_counts": c.plan_chunks_code([1, 2, 3], [0, 0, 0], 8, 16),
        "neg_counts_as_zero": c.plan_chunks_code([1, 2], [-5, 3], 8, 16),
        "max_experts_one": c.plan_chunks_code([1, 2, 3, 4], [1, 1, 1, 1], 1, 64),
        "empty": c.plan_chunks_code([], [], 8, 64),
        "invalid_max_experts": c.plan_chunks_code([1], [1], 0, 8),
        "invalid_max_tokens": c.plan_chunks_code([1], [1], 8, 0),
    }

    # 12) 65536 容量上限：填满后新建返回 -2，计数停在 65536
    c = ECSCore()
    i = 0
    while i < MAX_ENTRIES:
        c.touch(i, 0, 0, 0, i, 1.0)
        i += 1
    full_count = c.entry_count()
    overflow = c.touch(MAX_ENTRIES, 0, 0, 0, MAX_ENTRIES, 1.0)
    scenarios["capacity_cap"] = {
        "full_count": full_count,
        "overflow_code": overflow,
        "count_after": c.entry_count(),
    }

    return {"scenarios": scenarios}


def main() -> None:
    data = build_expected()
    out = Path(__file__).with_name("expected_ecs_core.json")
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    print(json.dumps(data["scenarios"]["victim_filters"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
