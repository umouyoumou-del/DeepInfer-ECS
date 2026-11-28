"""spec_decode 的常驻变异检验（P10）。

每条变异是一处「应被 test_spec_decode.ae 发现」的改错。判据比「fail > 0」更严，按断言标签的
**段名**（标签里第一个 ``[`` 之前的部分：mp / pk.gate / pk.mx / pk.tr / rt / bk / null / scr /
ng / proto / pset / aab / e2e / const）判定：

* ``must``：这些段**每一段**都至少要红一条——少了说明该语义没有被断言覆盖；
* ``may`` ：红的段必须全部落在这里——多了说明测试有隐藏耦合（改 A 却在 B 处红）。

两组集合都由「测试的哪一段调用了被改的函数、喂的是什么输入」推出，写在每条变异旁边，
**不来自实测**（先跑再抄就成了同义反复）。

最后两条变异作用在 ``draft_policy.ae`` 上：它们把 P10 修掉的两处缺陷原样放回去
（``k_for`` 忽略 ``t_base``、n-gram 同频决胜拿 ``-1`` 当哨兵），钉住这两处修正不再回退。

会写源文件，所以按 PORTING_STATUS §二 P8 坑位第 3 条的要求自带三件套：

1. **落盘备份**：变异前把每个目标写成 ``<目标>.orig``；启动时若发现残留备份（上次被强杀），
   先用备份还原再继续。``aether/`` 不在 git 里，没有版本控制可回滚。
2. **哨兵**：开跑前核对每条变异的每个锚点在目标里**恰好出现一次**，否则一个文件都不动就退出。
3. **sha256**：每次还原后比对；不一致立即中止并保留备份。SIGTERM 转 ``SystemExit``，让
   ``finally`` 有机会执行。

用法::

    python3 specdecode/mutation_check_spec_decode.py      # 退出码 = 判定不通过的变异数

环境变量 ``AETHER_BIN`` / ``AETHER_LIB`` 与 ``run_tests.sh`` 同义。
"""

from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent             # aether/specdecode/
TEST = HERE / "test_spec_decode.ae"
TARGETS = {"spec_decode.ae": HERE / "spec_decode.ae", "draft_policy.ae": HERE / "draft_policy.ae"}
# 与 run_tests.sh 同一套：环境变量优先，缺省落到 ~/aether（Windows 上用 AETHER_BIN 指向 aether.exe）。
AETHER = os.environ.get("AETHER_BIN") or os.path.expanduser("~/aether/bin/aether")
ENV_LIB = os.environ.get("AETHER_LIB") or os.path.expanduser("~/aether/assets/lib")

PK = {"pk.gate", "pk.mx", "pk.tr", "e2e"}          # 调 plan_k 的段


# (名字, 目标文件, [(锚点, 替换), ...], must, may, 说明)
MUTATIONS = [
    ("mp_starts_at_one", "spec_decode.ae",
     [("    i = 0\n    while i < n and draft[i] == picks[i]:", "    i = 1\n    while i < n and draft[i] == picks[i]:")],
     {"mp", "aab"}, {"mp", "aab", "e2e"},
     "match_prefix 从第 1 位起比：首位不同 / 空列表时 m 多 1"),
    ("mp_ignores_picks_len", "spec_decode.ae",
     [("    n = len(picks)\n    if len(draft) < len(picks):\n        n = len(draft)", "    n = len(draft)")],
     {"mp", "aab"}, {"mp", "aab", "e2e"},
     "只比到 len(draft)：draft 比 picks 长时越界（mp 与 aab 的输入里都有这种组合）"),
    ("pk_gate_ge", "spec_decode.ae",
     [("    if temperature > 0.0 and not allow_sampling:", "    if temperature >= 0.0 and not allow_sampling:")],
     {"pk.gate", "pk.mx", "pk.tr", "e2e"}, PK,
     "温度闸门 > 写成 >=：贪心（0.0 / -0.0）也被当成采样，k 恒 0"),
    ("pk_allow_ignored", "spec_decode.ae",
     [("    if temperature > 0.0 and not allow_sampling:", "    if temperature > 0.0:")],
     {"pk.gate", "pk.tr"}, PK,
     "allow_sampling 失效：只有 pk.gate 与 ctor_t_base_and_sampling 轨迹喂了温度 > 0 且 allow=true"),
    ("pk_remaining_lt1", "spec_decode.ae",
     [("    if remaining < 2:\n        return 0", "    if remaining < 1:\n        return 0")],
     {"pk.tr"}, PK,
     "remaining=1 不再提前返回：返回值仍被裁成 0，但 k_for 被调用、留下迟滞基准——"
     "单次调用的 pk.mx 看不见，只有 early_return_no_state 轨迹能抓到"),
    ("pk_cap_off_by_one", "spec_decode.ae",
     [("    cap = remaining - 1\n", "    cap = remaining\n")],
     {"pk.mx", "pk.tr", "e2e"}, PK,
     "裁剪上限少减 1：k 可以等于 remaining（会越过 max_new_tokens）"),
    ("pk_ngram_via_k_for", "spec_decode.ae",
     [("    if tier == int(draft_policy.Tier.NGRAM):\n        k = draft_policy.domain_cap(domain)",
       "    if false:\n        k = draft_policy.domain_cap(domain)")],
     {"pk.gate", "pk.mx", "pk.tr", "e2e"}, PK,
     "NGRAM 档不补域上限、改走 k_for（恒 0）"),
    ("rt_forgets_1b", "spec_decode.ae",
     [("    is_draft = tier == int(draft_policy.Tier.DRAFT_1B) or tier == int(draft_policy.Tier.DRAFT_4B)",
       "    is_draft = tier == int(draft_policy.Tier.DRAFT_4B)")],
     {"rt", "e2e"}, {"rt", "e2e"},
     "只降级 DRAFT_4B、忘了 DRAFT_1B（e2e 的 ngram 驱动正是 GENERAL 域的 DRAFT_1B 降级）"),
    ("rt_ignores_model_flag", "spec_decode.ae",
     [("    if is_draft and not has_draft_model:", "    if is_draft:")],
     {"rt", "e2e"}, {"rt", "e2e"},
     "有草稿模型也降级（e2e 的 draft 驱动 has_draft_model=true）"),
    ("scr_off_by_one", "spec_decode.ae",
     [("        start = len(history)\n", "        start = len(history) + 1\n")],
     {"scr", "pset", "e2e"}, {"scr", "pset", "e2e"},
     "脚本下标多 1（pset 的 hook_always 场景也调了 ScriptedProposer.propose）"),
    ("ng_proposes_one_less", "spec_decode.ae",
     [("        return self._index.propose(history, k)", "        return self._index.propose(history, k - 1)")],
     {"ng", "e2e"}, {"ng", "e2e"},
     "NgramProposer 少要一个 token"),
    ("ng_default_order_2", "spec_decode.ae",
     [('        self.name = "ngram"\n', '        self.name = "ngram"\n        order = 2\n')],
     {"ng"}, {"ng", "proto", "e2e"},
     "order 形参被覆盖成 2（默认值 3 的场景与显式 order 的场景一起变）"),
    ("pset_hook_ignored", "spec_decode.ae",
     [("            if picked != null:\n                return picked", "            if picked != null and false:\n                return picked")],
     {"pset"}, {"pset"},
     "per_request 钩子的结果被忽略，一律走 default_factory"),
    ("aab_keep_is_budget", "spec_decode.ae",
     [("    keep = budget - 1\n", "    keep = budget\n")],
     {"aab"}, {"aab", "e2e"},
     "budget 只留给草稿、没给第 m 位留位置：tokens 可以超过 budget（e2e 里 plan_k 已先裁剪，碰不到）"),
    ("aab_empty_picks_unguarded", "spec_decode.ae",
     [("    if len(picks) == 0:\n", "    if false:\n")],
     {"aab"}, {"aab", "e2e"},
     "空 picks 不再提前返回：变成 IndexError"),
    ("aab_bonus_from_draft", "spec_decode.ae",
     [("    tokens.append(picks[m])", "    tokens.append(draft[m])")],
     {"aab", "e2e"}, {"aab", "e2e"},
     "第 m 位取草稿而不是 target 的纠正 / bonus"),
    ("dp_k_for_ignores_t_base", "draft_policy.ae",
     [("        new_k = best_k(alpha, cap, self.t_base)", "        new_k = best_k(alpha, cap)"),
      ("            if tps(alpha, new_k, self.t_base) > tps(alpha, prev, self.t_base) * (1.0 + HYSTERESIS):",
       "            if tps(alpha, new_k) > tps(alpha, prev) * (1.0 + HYSTERESIS):")],
     {"pk.gate", "pk.mx", "pk.tr"}, PK,
     "P10 修正之一放回去：k_for 退回常数 BASE_STEP_MS（warm05 / warm20 / tb1 画像与漂移轨迹必红）"),
    ("dp_ngram_minus_one_sentinel", "draft_policy.ae",
     [("(cnt == best_cnt and (not have_best or tok < best_tok)):", "(cnt == best_cnt and (best_tok < 0 or tok < best_tok)):")],
     {"ng"}, {"ng", "e2e"},
     "P10 修正之二放回去：同频决胜拿 -1 当哨兵（neg_tie / mixed_tie 语料必红）"),
]

FAIL_RE = re.compile(r"^FAIL (\S+)$", re.MULTILINE)
COUNT_RE = re.compile(r"^---- pass=(\d+) fail=(\d+)$", re.MULTILINE)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def section(label: str) -> str:
    return label.split("[", 1)[0]


def run_test():
    env = dict(os.environ)
    env["AETHER_LIB"] = ENV_LIB
    proc = subprocess.run([AETHER, "run", str(TEST)], cwd=str(HERE.parent), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    m = COUNT_RE.search(out)
    if m is None:
        return None, None, FAIL_RE.findall(out), out
    return int(m.group(1)), int(m.group(2)), FAIL_RE.findall(out), out


def encode(text: str, crlf: bool) -> bytes:
    data = text.encode("utf-8")
    return data.replace(b"\n", b"\r\n") if crlf else data


def main() -> int:
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))

    for name, path in TARGETS.items():
        backup = path.with_name(path.name + ".orig")
        if backup.exists():
            path.write_bytes(backup.read_bytes())
            print(f"!! 发现上次运行残留的备份 {backup}，已用它还原 {name} 后再继续。")

    pristine = {name: path.read_bytes() for name, path in TARGETS.items()}
    hashes = {name: sha(data) for name, data in pristine.items()}
    crlf = {name: b"\r\n" in data for name, data in pristine.items()}

    # 哨兵：先全部核对，再动文件。
    for mid, target, pairs, must, may, _note in MUTATIONS:
        if not must <= may:
            print(f"!! [{mid}] must 不是 may 的子集，声明写错了")
            return 5
        for old, _new in pairs:
            hits = pristine[target].count(encode(old, crlf[target]))
            if hits != 1:
                print(f"!! [{mid}] 锚点在 {target} 里出现 {hits} 次（应为 1 次），脚本需与实现同步：{old!r}")
                return 5

    p, f, fails, out = run_test()
    print(f"[基线] pass={p} fail={f}")
    if p is None or f != 0 or p <= 0:
        print("基线不是全绿，变异检验没有判定力，中止。")
        print(out[-2000:])
        return 2

    for name, path in TARGETS.items():
        path.with_name(path.name + ".orig").write_bytes(pristine[name])

    results = []
    for mid, target, pairs, must, may, note in MUTATIONS:
        path = TARGETS[target]
        mutated = pristine[target]
        for old, new in pairs:
            mutated = mutated.replace(encode(old, crlf[target]), encode(new, crlf[target]), 1)
        path.write_bytes(mutated)
        try:
            mp, mf, mfails, mout = run_test()
        finally:
            path.write_bytes(pristine[target])
        if sha(path.read_bytes()) != hashes[target]:
            print(f"!! [{mid}] 还原后 {target} 的 sha256 与原文不符；备份保留在 {path}.orig，中止。")
            return 3
        if mp is None:
            print(f"[{mid}] 无汇总行（编译失败？）——变异写法无效，不算命中")
            print("    " + "\n    ".join(mout.strip().splitlines()[-4:]))
            results.append((mid, "INVALID", {}, must, may))
            continue
        counts: dict = {}
        for label in mfails:
            counts[section(label)] = counts.get(section(label), 0) + 1
        hit = set(counts)
        extra = hit - may
        missing = must - hit
        ok = mf > 0 and not extra and not missing
        verdict = "PASS" if ok else "FAIL"
        print(f"[{mid}] pass={mp} fail={mf} 段={dict(sorted(counts.items()))} -> {verdict}")
        if missing:
            print(f"    少红（该语义没覆盖）：{sorted(missing)}")
        if extra:
            print(f"    多红（隐藏耦合）：{sorted(extra)}")
        results.append((mid, verdict, counts, must, may))

    for name, path in TARGETS.items():
        if sha(path.read_bytes()) != hashes[name]:
            print(f"!! {name} 未能还原；备份保留在 {path}.orig")
            return 3
        path.with_name(path.name + ".orig").unlink()
    print("\n两个目标文件均已还原（sha256 与改前一致），落盘备份已删除。")

    p, f, _fails, _out = run_test()
    print(f"[复跑] pass={p} fail={f}")
    if f != 0:
        print("!! 还原后不再全绿")
        return 4

    print("\n==== 变异检验汇总（判据：fail>0、红段 ⊇ must、红段 ⊆ may）====")
    bad = 0
    for mid, verdict, counts, must, may in results:
        if verdict != "PASS":
            bad += 1
        total = sum(counts.values())
        print(f"  {mid:28s} {verdict:7s} fail={total:<4d} must={','.join(sorted(must))}")
    print(f"\n通过 {len(results) - bad} / {len(results)}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
