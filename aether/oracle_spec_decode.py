"""``deepinfer/engine/spec_decode.py`` 的 oracle：直接 exec 原版源码生成 Aether 侧基准。

基准来自**原版那一行代码**，不是照抄：本脚本按文件路径加载生产的
``deepinfer/engine/draft_policy.py`` 与 ``deepinfer/engine/spec_decode.py``
（``importlib`` 的 ``exec_module`` 就是对原文 ``exec``），只在 ``sys.modules`` 里放两个
**空的命名空间包**占位，使 ``deepinfer/engine/__init__.py``（它会拖进 torch）根本不执行。
两个被测文件本身不 import torch，故**不需要任何桩**；脚本末尾断言 torch 从未被导入。

输出 ``specdecode/expected_spec_decode.json``。编码约定（与 test_gguf_index.ae 同构）：

* 一个探针的结果是 ``"OK:<值>"`` 或 ``"ERR:<异常类名>:<消息>"``；
* int 列表编码成 ``[1,2,3]``（无空格），``(tokens, m)`` 编码成 ``[..]|m``；
* 浮点一律 ``struct.pack("<d")`` 的 16 位十六进制位模式，绕开 ``str()`` 的呈现差异；
* 输入里的浮点写成 ``repr()`` 字符串（``"nan"`` / ``"-0.0"`` / ``"5e-324"`` …），两侧都用
  ``float(...)`` 解析——JSON 里放不下 NaN，也不该让 JSON 库去决定 ``-0.0`` 的形态。

覆盖面（每段都对应原版的一个入口；带状态的入口按**操作序列**录，逐步比对）：

  const     spec_decode 再导出的常量与它用到的 TIER / DOMAIN 取值
  mp        match_prefix：12 × 12 的列表笛卡尔积
  pk.gate   plan_k 的温度 / allow_sampling 闸门（含 nan、-0.0、5e-324、±inf）
  pk.mx     plan_k 矩阵：6 种策略画像 × 6 档 × 5 域 × 10 种 remaining，每格录结果与调用后的公开状态
  pk.tr     plan_k / k_for 的带状态轨迹：迟滞、提前返回不碰状态、裁剪不入状态、T_base 漂移、冷却
  rt        resolve_tier：5 域 × 13 个 α × 有无草稿模型
  bk        plan_batch_km1
  null / scr / ng / proto / pset   三个提案器、协议判定、ProposerSet 的调用日志
  aab       accepted_and_bonus：6 × 12 × 8 笛卡尔积（含 IndexError 路径）+ 返回值不别名
  e2e       三条端到端驱动：完美脚本、n-gram 档全链路、草稿档 + T_base 漂移

重跑幂等：同一份源码重跑，输出逐字节相同（``meta`` 里记了两个源文件的 sha256）。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
import types
from pathlib import Path

# 按路径加载原版时不要往 deepinfer/engine/__pycache__ 里写 .pyc：基准侧不在只读的 Python 树里留任何东西。
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent            # aether/
REPO = HERE.parent
DP_PATH = REPO / "deepinfer" / "engine" / "draft_policy.py"
SD_PATH = REPO / "deepinfer" / "engine" / "spec_decode.py"
OUT = HERE / "specdecode" / "expected_spec_decode.json"


# ------------------------------------------------------------------ 加载原版


def _install_namespace() -> None:
    """只放空的命名空间包：deepinfer/engine/__init__.py 会 import kv_cache → torch，不能执行。"""
    for name, path in (("deepinfer", REPO / "deepinfer"), ("deepinfer.engine", REPO / "deepinfer" / "engine")):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(path)]
            sys.modules[name] = pkg


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)                # = exec(原版源码)
    return module


_install_namespace()
dp = _load("deepinfer.engine.draft_policy", DP_PATH)
sd = _load("deepinfer.engine.spec_decode", SD_PATH)


# ------------------------------------------------------------------ 编码


def f_hex(x: float) -> str:
    return struct.pack("<d", x).hex()


def enc_ints(xs) -> str:
    return "[" + ",".join(str(int(v)) for v in xs) + "]"


def enc_bool(b: bool) -> str:
    return "true" if b else "false"


def outcome(fn) -> str:
    try:
        return "OK:" + fn()
    except Exception as exc:                        # noqa: BLE001 —— 异常本身就是被测的可观测面
        return f"ERR:{type(exc).__name__}:{exc}"


# ------------------------------------------------------------------ 策略操作回放


def new_policy(t_base: str):
    return dp.DraftPolicy(t_base=float(t_base))


def apply(policy, op: dict) -> str | None:
    """执行一个操作；有返回值的操作给出编码后的结果。"""
    kind = op["op"]
    if kind == "record":
        policy.record(op["tier"], op["domain"], op["position"], op["accepted"], op["drafted"],
                      float(op["step_ms"]))
        return None
    if kind == "advance":
        policy.advance(op["n"])
        return None
    if kind == "plan_k":
        return outcome(lambda: str(sd.plan_k(
            policy, tier=op["tier"], domain=op["domain"], position=op["position"],
            temperature=float(op["temperature"]), remaining=op["remaining"],
            allow_sampling=op["allow_sampling"])))
    if kind == "k_for":
        return outcome(lambda: str(policy.k_for(op["tier"], op["domain"], op["position"])))
    if kind == "state":
        return state_of(policy, op["tier"], op["domain"], op["position"])
    raise ValueError(f"unknown op {kind!r}")


def state_of(policy, tier: int, domain: int, position: int) -> str:
    """调用后的**公开**状态：tick | t_base 位模式 | α 位模式 | 是否冷却。"""
    return "|".join([
        str(policy.tick),
        f_hex(policy.t_base),
        f_hex(policy.alpha_of(tier, domain, position)),
        enc_bool(policy.in_cooldown(tier, domain, position)),
    ])


def rec(tier, domain, position, accepted, drafted, step_ms) -> dict:
    return {"op": "record", "tier": tier, "domain": domain, "position": position,
            "accepted": accepted, "drafted": drafted, "step_ms": step_ms}


def pk(tier, domain, position, remaining, temperature="0.0", allow_sampling=False) -> dict:
    return {"op": "plan_k", "tier": tier, "domain": domain, "position": position,
            "temperature": temperature, "remaining": remaining, "allow_sampling": allow_sampling}


def kf(tier, domain, position) -> dict:
    return {"op": "k_for", "tier": tier, "domain": domain, "position": position}


def st(tier, domain, position) -> dict:
    return {"op": "state", "tier": tier, "domain": domain, "position": position}


# ------------------------------------------------------------------ 段：常量


def build_const() -> dict:
    return {
        "DOMAIN_GENERAL": sd.DOMAIN_GENERAL,
        "DOMAIN_MATH": dp.DOMAIN_MATH,
        "DOMAIN_CODE": dp.DOMAIN_CODE,
        "TIER_FALLBACK": dp.TIER_FALLBACK,
        "TIER_NGRAM": dp.TIER_NGRAM,
        "TIER_DRAFT_1B": dp.TIER_DRAFT_1B,
        "TIER_DRAFT_4B": dp.TIER_DRAFT_4B,
        # DOMAIN_CAP 是 dict：再导出的就是 draft_policy 的同一个对象；未知域经 .get(…, 0) 得 0
        "DOMAIN_CAP": {str(d): sd.DOMAIN_CAP.get(d, 0) for d in (0, 1, 2, 5, -1)},
        "cap_is_same_object": sd.DOMAIN_CAP is dp.DOMAIN_CAP,
    }


# ------------------------------------------------------------------ 段：match_prefix

LISTS = [[], [1], [2], [1, 2], [1, 3], [2, 2], [1, 2, 3], [1, 2, 4], [1, 2, 3, 4], [7, 2, 3],
         [-1, -2], [4611686018427387904, 5]]


def build_mp() -> list:
    cases = []
    for draft in LISTS:
        for picks in LISTS:
            cases.append({"draft": draft, "picks": picks,
                          "out": outcome(lambda: str(sd.match_prefix(draft, picks)))})
    return cases


# ------------------------------------------------------------------ 段：plan_k

# 被「预热」的键：两档 DRAFT 与一个未知档 7 × 三个已知域与一个未知域 5，位置 0。
WARM_KEYS = [(t, d, 0) for t in (2, 3, 7) for d in (0, 1, 2, 5)]


def warm_ops(step_ms: str, accepted: int, drafted: int, rounds: int) -> list:
    return [rec(t, d, p, accepted, drafted, step_ms) for _ in range(rounds) for (t, d, p) in WARM_KEYS]


PROFILES = {
    "fresh": {"t_base": "4.5", "ops": []},
    "warm45": {"t_base": "4.5", "ops": warm_ops("4.5", 4, 4, 2)},
    "warm05": {"t_base": "4.5", "ops": warm_ops("0.5", 3, 4, 2)},          # T_base 降到 ≈0.5
    "warm20": {"t_base": "4.5", "ops": warm_ops("20.0", 3, 4, 2)},         # T_base 升到 ≈20
    "cool": {"t_base": "4.5", "ops": warm_ops("4.5", 0, 4, 3) + [{"op": "advance", "n": 5}]},
    "tb1": {"t_base": "1.0", "ops": warm_ops("1.0", 2, 4, 1)},             # 构造参数 t_base=1.0
}

TIERS = [0, 1, 2, 3, 7, -1]
DOMAINS = [0, 1, 2, 5, -1]
REMAINING = [-1, 0, 1, 2, 3, 4, 5, 7, 9, 64]
TEMPERATURES = ["0.0", "-0.0", "0.7", "5e-324", "1e-300", "-1.0", "nan", "inf", "-inf"]


def run_profile(name: str):
    prof = PROFILES[name]
    policy = new_policy(prof["t_base"])
    for op in prof["ops"]:
        apply(policy, op)
    return policy


def build_pk_gate() -> list:
    cases = []
    for profile in ("fresh", "warm05"):
        for tier in (1, 2):
            for domain in (1, 2):
                for temperature in TEMPERATURES:
                    for allow in (False, True):
                        policy = run_profile(profile)
                        op = pk(tier, domain, 0, 64, temperature, allow)
                        cases.append({"profile": profile, "call": op, "out": apply(policy, op),
                                      "state": state_of(policy, tier, domain, 0)})
    return cases


def build_pk_mx() -> list:
    cases = []
    for profile in PROFILES:
        for tier in TIERS:
            for domain in DOMAINS:
                for remaining in REMAINING:
                    policy = run_profile(profile)
                    op = pk(tier, domain, 0, remaining)
                    cases.append({"profile": profile, "call": op, "out": apply(policy, op),
                                  "state": state_of(policy, tier, domain, 0)})
    return cases


def trace(name: str, t_base: str, ops: list) -> dict:
    policy = new_policy(t_base)
    steps = []
    for op in ops:
        out = apply(policy, op)
        step = dict(op)
        if out is not None:
            step["out"] = out
        steps.append(step)
    return {"name": name, "t_base": t_base, "steps": steps}


def build_pk_tr() -> list:
    G, C, M = dp.DOMAIN_GENERAL, dp.DOMAIN_CODE, dp.DOMAIN_MATH
    D1, D4, NG, FB = dp.TIER_DRAFT_1B, dp.TIER_DRAFT_4B, dp.TIER_NGRAM, dp.TIER_FALLBACK
    traces = []

    # 1) 8% 迟滞：第一次 k_for 定下 k，之后 α 小幅变化不切换，大幅变化才切换。
    ops = [rec(D1, G, 0, 4, 4, "4.5"), rec(D1, G, 0, 4, 4, "4.5"), pk(D1, G, 0, 64), st(D1, G, 0)]
    for acc in (3, 3, 2, 2, 1, 1, 0, 0, 4, 4, 4, 4):
        ops += [rec(D1, G, 0, acc, 4, "4.5"), pk(D1, G, 0, 64), st(D1, G, 0)]
    traces.append(trace("hysteresis", "4.5", ops))

    # 2) 提前返回（温度 / remaining）不调 k_for、不碰状态：之后第一次真调用不受迟滞约束（得 5）。
    #    对照组在同一时刻显式调了一次 k_for（记下 6），后面同样的输入被迟滞压在 6。
    common_head = [rec(D1, G, 0, 4, 4, "4.5")] * 2
    tail = [rec(D1, G, 0, 2, 4, "4.5"), pk(D1, G, 0, 64), st(D1, G, 0)]
    traces.append(trace("early_return_no_state", "4.5", common_head + [
        pk(D1, G, 0, 1), pk(D1, G, 0, 0), pk(D1, G, 0, 64, "0.7"), pk(D1, G, 0, -3)] + tail))
    traces.append(trace("early_kfor_control", "4.5", common_head + [kf(D1, G, 0)] + tail))

    # 3) remaining 裁剪只作用于返回值，k_for 记住的是未裁剪的 k。
    traces.append(trace("clamp_not_stored", "4.5", [
        rec(D1, C, 0, 4, 4, "4.5"), rec(D1, C, 0, 4, 4, "4.5"),
        pk(D1, C, 0, 3), pk(D1, C, 0, 2), pk(D1, C, 0, 64), kf(D1, C, 0), pk(D1, C, 0, 5)]))

    # 4) T_base 漂移改变 best_k：record 的 step_ms 进 EWMA，k_for 用的是**当前** t_base。
    #    每一步都在一个**新**位置上先记两次（α≈0.6957）再第一次 plan_k——第一次调用不受迟滞
    #    约束，返回值就是 best_k(α, 6, 当前 t_base)：t_base 从 4.5 降到 0.418 再升到 55.906，
    #    k 随之 5→4→3→2→…→5。若 k_for 忽略 t_base（退回常数 4.5），这里每步都是 5。
    ops = []
    schedule = ("0.3",) * 8 + ("60.0",) * 6
    for i, step_ms in enumerate(schedule):
        pos = 100 + i
        ops += [rec(D1, G, pos, 3, 4, step_ms), rec(D1, G, pos, 3, 4, step_ms), pk(D1, G, pos, 64),
                st(D1, G, pos)]
    traces.append(trace("t_base_drift_fresh_keys", "4.5", ops))
    # 同一个键上 t_base 再怎么漂，8% 迟滞都压得住（本节实测没有一种排程能让它切换）——这也是行为。
    ops = [rec(D4, C, 2, 3, 4, "4.5"), pk(D4, C, 2, 64)]
    for step_ms in ("0.3",) * 6 + ("60.0",) * 6:
        ops += [rec(D4, C, 2, 3, 4, step_ms), pk(D4, C, 2, 64), kf(D4, C, 2), st(D4, C, 2)]
    traces.append(trace("t_base_drift_same_key", "4.5", ops))

    # 5) 冷却：连续 3 步低接受率 → 32 步内 k=0；tick 走过冷却窗口后恢复。
    ops = [rec(D1, G, 3, 0, 4, "4.5"), pk(D1, G, 3, 64), st(D1, G, 3),
           rec(D1, G, 3, 0, 4, "4.5"), pk(D1, G, 3, 64), st(D1, G, 3),
           rec(D1, G, 3, 0, 4, "4.5"), pk(D1, G, 3, 64), st(D1, G, 3),
           {"op": "advance", "n": 31}, pk(D1, G, 3, 64), st(D1, G, 3),
           {"op": "advance", "n": 1}, pk(D1, G, 3, 64), st(D1, G, 3),
           rec(D1, G, 3, 4, 4, "4.5"), pk(D1, G, 3, 64), st(D1, G, 3)]
    traces.append(trace("cooldown", "4.5", ops))

    # 6) NGRAM / FALLBACK 档不经 k_for；未知档 7 走 k_for；未知域 5 的上限为 0。
    traces.append(trace("tier_domain_edges", "4.5", [
        pk(NG, M, 0, 64), pk(NG, G, 0, 64), pk(NG, C, 0, 64), pk(NG, 5, 0, 64), pk(NG, C, 0, 4),
        pk(FB, C, 0, 64), kf(FB, C, 0), kf(NG, C, 0),
        rec(7, C, 0, 4, 4, "4.5"), pk(7, C, 0, 64), pk(7, 5, 0, 64), kf(7, 5, 0), st(7, C, 0)]))

    # 7) 构造参数 t_base 与 allow_sampling 打开时的同一条路径。
    traces.append(trace("ctor_t_base_and_sampling", "0.8", [
        pk(D1, G, 0, 64, "0.7", True), rec(D1, G, 0, 3, 4, "0.8"), pk(D1, G, 0, 64, "1.5", True),
        pk(D1, G, 0, 64, "1.5", False), kf(D1, G, 0), st(D1, G, 0)]))
    return traces


# ------------------------------------------------------------------ 段：resolve_tier / batch

ALPHAS = ["0.0", "0.1", "0.34999999999999997", "0.35", "0.5", "0.7999999999999999", "0.8",
          "0.95", "1.0", "-0.1", "nan", "inf", "-inf"]


def build_rt() -> list:
    cases = []
    for domain in DOMAINS:
        for alpha in ALPHAS:
            for has_model in (False, True):
                cases.append({"domain": domain, "alpha": alpha, "has_draft_model": has_model,
                              "out": outcome(lambda: str(sd.resolve_tier(
                                  domain, float(alpha), has_draft_model=has_model)))})
    return cases


BATCHES = [[], [0], [8], [6, 3, 8], [6, 0, 8], [3, 3], [-1, 5], [5, -1], [8, 7, 6, 5, 4, 3, 2, 1],
           [1, 2, 3, 4, 5, 6, 7, 8], [1099511627776, 3], [6, 6, 6, 2, 6]]


def build_bk() -> list:
    return [{"ks": ks, "out": outcome(lambda: str(sd.plan_batch_km1(ks)))} for ks in BATCHES]


# ------------------------------------------------------------------ 段：提案器

HISTORIES = [[], [1], [1, 2], [9, 9, 9], [5, 5, 5, 5], [1, 2, 3, 4, 5], [0, 0, 0, 0, 0, 0]]
KS = [-2, 0, 1, 2, 3, 5, 8]


def build_null() -> dict:
    p = sd.NullProposer()
    return {
        "name": p.name,
        "class_name": sd.NullProposer.name,
        "cases": [{"history": h, "k": k, "out": outcome(lambda: enc_ints(p.propose(h, k)))}
                  for h in ([], [1, 2], [7]) for k in (-1, 0, 3)],
    }


SCRIPTS = [[], [10, 11, 12, 13, 14], [7], [3, -1, 4, -1, 5, -9]]


def build_scr() -> dict:
    cases = []
    for script in SCRIPTS:
        p = sd.ScriptedProposer(script)
        for h in HISTORIES:
            for k in KS:
                cases.append({"script": script, "history": h, "k": k,
                              "out": outcome(lambda: enc_ints(p.propose(h, k)))})
    # 别名：构造后改输入列表不影响脚本；改 propose 的返回值不影响下一次 propose。
    src = [1, 2, 3]
    p = sd.ScriptedProposer(src)
    src.append(99)
    src[0] = 42
    after_input_mutation = enc_ints(p.propose([], 8))
    got = p.propose([], 2)
    got.append(77)
    got[0] = 55
    after_output_mutation = enc_ints(p.propose([], 8))
    return {"name": p.name, "cases": cases,
            "alias": {"after_input_mutation": after_input_mutation,
                      "after_output_mutation": after_output_mutation}}


# 语料：每个语料是若干次 observe 的参数。负 token id 专门用来暴露「用 -1 当『还没选』哨兵」的写法。
CORPORA = {
    "none": [],
    "pytest": [[1, 2, 5], [4, 2, 3]],
    "repeat": [[1, 2, 3, 1, 2, 3, 1, 2, 4]],
    "same": [[5, 5, 5, 5, 5]],
    "neg_tie": [[-9, 1, -7, 1, -5]],
    "mixed_tie": [[9, -2, 9, 3]],
    "freq": [[1, 2, 3], [1, 2, 3], [1, 2, 4]],
    "zigzag": [[3, 1, 2, 3, 2, 1], [2, 3]],
}
NG_HISTORIES = {
    "none": [[], [1, 2]],
    "pytest": [[], [1, 2], [2], [4, 2], [9]],
    "repeat": [[1, 2], [3, 1, 2], [2, 3], [4], [1]],
    "same": [[5], [5, 5, 5], [6]],
    "neg_tie": [[1], [-7, 1], [-9], [-5]],
    "mixed_tie": [[9], [-2, 9], [3]],
    "freq": [[1, 2], [2], [1]],
    "zigzag": [[3], [2], [1, 2], [2, 3], [3, 2]],
}


def build_ng() -> dict:
    cases = []
    for corpus_name, corpus in CORPORA.items():
        for order in (0, 1, 2, 3, 4):
            for history in NG_HISTORIES[corpus_name]:
                for k in (0, 1, 3, 6):
                    p = sd.NgramProposer(order=order)
                    for chunk in corpus:
                        p.observe(chunk)
                    cases.append({"corpus": corpus_name, "order": order, "history": history, "k": k,
                                  "out": outcome(lambda: enc_ints(p.propose(history, k)))})
    # 默认 order=3；observe 之后再 observe 会累加计数（同一个实例上交替观察 / 提案）。
    p = sd.NgramProposer()
    seq = []
    p.observe([1, 2, 3, 9])
    seq.append(enc_ints(p.propose([1, 2], 3)))
    p.observe([1, 2, 3, 7])
    p.observe([2, 3, 7])
    seq.append(enc_ints(p.propose([1, 2], 3)))
    seq.append(enc_ints(p.propose([2, 3], 2)))
    return {"name": p.name, "default_order": p.order, "corpora": CORPORA, "cases": cases, "incremental": seq}


class _OnlyPropose:
    def propose(self, history, k):
        return []


class _OnlyName:
    name = "only_name"


def build_proto() -> dict:
    return {
        "NullProposer": isinstance(sd.NullProposer(), sd.DraftProposer),
        "NgramProposer": isinstance(sd.NgramProposer(), sd.DraftProposer),
        "ScriptedProposer": isinstance(sd.ScriptedProposer([]), sd.DraftProposer),
        "only_propose": isinstance(_OnlyPropose(), sd.DraftProposer),
        "only_name": isinstance(_OnlyName(), sd.DraftProposer),
    }


def build_pset() -> dict:
    """ProposerSet 的调用日志。场景代码两侧逐行同构，记录的是原版 ProposerSet 的行为。"""
    out = {}

    log: list = []

    def factory(req):
        log.append(req)
        return sd.NullProposer()

    s = sd.ProposerSet(factory)
    p1, p2, p3 = s.for_request("a"), s.for_request("b"), s.for_request("a")
    out["default_only"] = "log=%s;names=%s,%s,%s;p1_is_p3=%s;p1_is_p2=%s" % (
        ",".join(log), p1.name, p2.name, p3.name, enc_bool(p1 is p3), enc_bool(p1 is p2))

    log.clear()
    mine = sd.ScriptedProposer([7, 8])
    s = sd.ProposerSet(factory, per_request=lambda r: mine if r == "a" else None)
    q1, q2, q3 = s.for_request("a"), s.for_request("b"), s.for_request("a")
    out["hook_wins"] = "log=%s;names=%s,%s,%s;q1_is_mine=%s;q3_is_mine=%s;q2_propose=%s" % (
        ",".join(log), q1.name, q2.name, q3.name, enc_bool(q1 is mine), enc_bool(q3 is mine),
        enc_ints(q2.propose([0], 3)))

    log.clear()
    s = sd.ProposerSet(factory, per_request=lambda r: None)
    r1, r2 = s.for_request("a"), s.for_request("c")
    out["hook_none"] = "log=%s;names=%s,%s;r1_is_r2=%s" % (
        ",".join(log), r1.name, r2.name, enc_bool(r1 is r2))

    log.clear()
    s = sd.ProposerSet(factory, per_request=lambda r: mine)
    t1, t2 = s.for_request("x"), s.for_request("y")
    out["hook_always"] = "log=%s;t1_is_mine=%s;t2_is_mine=%s;propose=%s" % (
        ",".join(log), enc_bool(t1 is mine), enc_bool(t2 is mine), enc_ints(t1.propose([], 5)))
    return out


# ------------------------------------------------------------------ 段：accepted_and_bonus

AAB_DRAFTS = [[], [1], [1, 2], [1, 2, 3], [5, 6, 7, 8], [-1, 0]]
AAB_PICKS = [[], [1], [9], [1, 2], [1, 9], [1, 2, 3], [1, 2, 3, 42], [1, 2, 9, 42], [9, 2, 3, 42],
             [5, 6, 7, 8, 1], [5, 9, 7, 8, 1], [-1, 0, 7]]
AAB_BUDGETS = [-1, 0, 1, 2, 3, 4, 5, 64]


def enc_aab(result) -> str:
    tokens, m = result
    return enc_ints(tokens) + "|" + str(m)


def build_aab() -> dict:
    cases = []
    for draft in AAB_DRAFTS:
        for picks in AAB_PICKS:
            for budget in AAB_BUDGETS:
                cases.append({"draft": draft, "picks": picks, "budget": budget,
                              "out": outcome(lambda: enc_aab(sd.accepted_and_bonus(draft, picks, budget=budget)))})
    # 别名：返回的 tokens 是新列表，改它不动 draft。
    draft = [1, 2, 3]
    tokens, _m = sd.accepted_and_bonus(draft, [1, 2, 3, 4], budget=64)
    tokens.append(99)
    tokens[0] = 55
    return {"cases": cases, "alias_draft_after": enc_ints(draft), "alias_tokens_after": enc_ints(tokens)}


# ------------------------------------------------------------------ 段：端到端驱动


def e2e_perfect() -> dict:
    """tests/engine/test_spec_decode.py 末条用例的逐步展开：草稿全对时一次接受 m+1 个。"""
    truth = [11, 12, 13, 14, 15, 16]
    budget = len(truth)
    prop = sd.ScriptedProposer(truth)
    out: list = []
    steps = []
    while len(out) < budget:
        hist = list(out)
        k = min(3, budget - len(hist) - 1)
        draft = prop.propose(hist, k)
        picks = truth[len(hist): len(hist) + len(draft) + 1]
        tokens, m = sd.accepted_and_bonus(draft, picks, budget=budget - len(hist))
        steps.append("k=%d;draft=%s;picks=%s;tokens=%s;m=%d" % (k, enc_ints(draft), enc_ints(picks),
                                                               enc_ints(tokens), m))
        if not tokens:
            break
        out.extend(tokens)
    return {"steps": steps, "out": enc_ints(out)}


def e2e_pipeline(name: str) -> dict:
    """调度器 decode 循环的纯逻辑预演（两侧逐行同构，见 test_spec_decode.ae 的同名函数）。

    * ngram：没有草稿模型。α 取 TIER_NGRAM 档的统计（P6 §7.2 的公共信号），resolve_tier
      降级到 NGRAM，k 取域上限，草稿来自观察过 prompt 的 NgramProposer。
    * draft：有草稿模型（用一份「每 5 个错 1 个」的脚本当替身）。α 取 TIER_DRAFT_1B 档的
      统计，k 来自 policy.k_for；每步 step_ms 不同，T_base 漂移直接影响 k。
    """
    domain = dp.DOMAIN_CODE if name == "draft" else dp.DOMAIN_GENERAL
    if name == "ngram":
        motif = [4, 8, 15, 16, 23, 42]
        context = motif * 4 + [7] + motif * 2
        prompt = context[:16]
        truth = context[16:16 + 30]
        proposer = sd.NgramProposer(order=3)
        proposer.observe(prompt)
        has_model = False
        alpha_tier = dp.TIER_NGRAM
        step_cycle = ["4.5", "5.0", "4.0"]
    else:
        truth = [(i * 7 + 3) % 50 for i in range(30)]
        noisy = [t + 1000 if i % 5 == 3 else t for i, t in enumerate(truth)]
        prompt = []
        proposer = sd.ScriptedProposer(noisy)
        has_model = True
        alpha_tier = dp.TIER_DRAFT_1B
        step_cycle = ["2.0", "9.0", "0.6", "14.0", "3.3"]
    policy = dp.DraftPolicy()
    budget = len(truth)
    out: list = []
    steps = []
    step = 0
    while len(out) < budget and step < 80:
        remaining = budget - len(out)
        position = 0
        alpha = policy.alpha_of(alpha_tier, domain, position)
        tier = sd.resolve_tier(domain, alpha, has_draft_model=has_model)
        k = sd.plan_k(policy, tier=tier, domain=domain, position=position, temperature=0.0,
                      remaining=remaining)
        hist = (prompt + out) if name == "ngram" else list(out)
        draft = proposer.propose(hist, k) if k > 0 else []
        picks = truth[len(out): len(out) + len(draft) + 1]
        tokens, m = sd.accepted_and_bonus(draft, picks, budget=remaining)
        step_ms = step_cycle[step % len(step_cycle)]
        if len(draft) > 0:
            policy.record(tier, domain, position, m, len(draft), float(step_ms))
        policy.advance(1)
        out.extend(tokens)
        steps.append("tier=%d;k=%d;draft=%s;tokens=%s;m=%d;alpha=%s;t_base=%s;tick=%d" % (
            tier, k, enc_ints(draft), enc_ints(tokens), m, f_hex(alpha), f_hex(policy.t_base), policy.tick))
        step += 1
    return {"steps": steps, "out": enc_ints(out), "truth": enc_ints(truth)}


# ------------------------------------------------------------------ 组装


def build() -> dict:
    return {
        "meta": {
            "source_sha256": {
                "deepinfer/engine/spec_decode.py": hashlib.sha256(SD_PATH.read_bytes()).hexdigest(),
                "deepinfer/engine/draft_policy.py": hashlib.sha256(DP_PATH.read_bytes()).hexdigest(),
            },
            "python": sys.version.split()[0],
        },
        "const": build_const(),
        "mp": build_mp(),
        "profiles": PROFILES,
        "pk_gate": build_pk_gate(),
        "pk_mx": build_pk_mx(),
        "pk_tr": build_pk_tr(),
        "rt": build_rt(),
        "bk": build_bk(),
        "null": build_null(),
        "scr": build_scr(),
        "ng": build_ng(),
        "proto": build_proto(),
        "pset": build_pset(),
        "aab": build_aab(),
        "e2e": {"perfect": e2e_perfect(), "ngram": e2e_pipeline("ngram"), "draft": e2e_pipeline("draft")},
    }


def main() -> None:
    doc = build()
    assert "torch" not in sys.modules, "spec_decode / draft_policy 不应拖进 torch"
    text = json.dumps(doc, ensure_ascii=False, indent=1) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(REPO)}  ({len(text.encode('utf-8'))} bytes, "
          f"sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]})")


if __name__ == "__main__":
    main()
