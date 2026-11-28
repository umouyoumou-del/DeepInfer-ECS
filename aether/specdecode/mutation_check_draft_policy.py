"""draft_policy.ae 的变异测试：证明 test_draft_policy.ae 的断言有判别力。

做法（与 P3/P4 的 mutation_check*.py 同思路）：
  对 ``specdecode/draft_policy.ae`` 逐条注入一个「语义上应该被抓到」的小变异，
  把变异体临时写回原路径，跑 ``specdecode/test_draft_policy.ae``，要求 fail>0；
  跑完恢复原文。任何一条变异若仍 fail=0，说明对应断言形同虚设。

要点：
  * 全程用**二进制**读写，避免 Windows 下文本模式把 LF 转成 CRLF 污染源文件。
  * 每条变异都基于原始字节做一次替换，互不叠加；结束必恢复并校验哈希。
  * 只收「在本基准上确实改变某个被断言值」的变异。**剔除**两条不可测的假变异：
      - ``best_k`` 同分取大 k：本基准的 α∈{0.5,0.6,0.7,0.8,0.85} 上 TPS 曲线无平局，
        同分分支从不执行，改了也测不出来（已用 oracle 逐 α 核验）。
      - ``select_tier`` 的 CODE 阈值 0.8→0.7：tier_cases 只在 α∈{0.2,0.5,0.85}
        取点，0.7 与 0.8 在这些点判定相同 → 不可测。改为 0.8→0.9（0.85 落回 1B）。
  * 行为类变异一律改**使用点**而不是常量，以免被 test_constants 抢先命中、
    从而只证明「常量被断言」而证明不了「逻辑被断言」。
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "draft_policy.ae"
TEST = ROOT / "test_draft_policy.ae"
# 与 run_tests.sh 同一套：环境变量优先，缺省落到 ~/aether（Windows 上用 AETHER_BIN 指向 aether.exe）。
AETHER = os.environ.get("AETHER_BIN") or os.path.expanduser("~/aether/bin/aether")
ENV_LIB = os.environ.get("AETHER_LIB") or os.path.expanduser("~/aether/assets/lib")


# (名字, 原文片段, 变异后片段) —— 每条都是一处「应被断言发现」的改动。
# 片段用 bytes，避免任何编码/换行层面的意外。
MUTATIONS = [
    # -- 纯函数：T_step 闭式 --------------------------------------------
    (
        "p_step_no_draft_cost",
        # P10：p_step_ms 补回与原版同签名的 t_base / growth / c 形参，锚点随之同步，语义不变。
        b"    return t_base * (1.0 + growth * float(k)) + c * float(k)",
        b"    return t_base * (1.0 + growth * float(k))",
    ),
    # -- 纯函数：τ 少累加一项 ------------------------------------------
    (
        "tau_omits_a_term",
        b"    acc: float = 1.0\n    s: float = 1.0\n    i: int = 0\n    while i < k:\n"
        b"        acc = acc * alpha\n        s = s + acc\n        i = i + 1",
        b"    acc: float = 1.0\n    s: float = 1.0\n    i: int = 1\n    while i < k:\n"
        b"        acc = acc * alpha\n        s = s + acc\n        i = i + 1",
    ),
    # -- 纯函数：best_k 比较方向反了 -----------------------------------
    (
        "best_k_inverted",
        b"        if score > best_score + 1e-12:",
        b"        if score < best_score + 1e-12:",
    ),
    # -- 迟滞失效（改使用点：把 (1+HYSTERESIS) 变成 (1+0.0)）----------
    (
        "hysteresis_disabled",
        # P10：k_for 改用 self.t_base，锚点随之同步，语义不变。
        b"            if tps(alpha, new_k, self.t_base) > tps(alpha, prev, self.t_base) * (1.0 + HYSTERESIS):",
        b"            if tps(alpha, new_k, self.t_base) > tps(alpha, prev, self.t_base) * (1.0 + 0.0):",
    ),
    # -- 冷却阈值失效（改使用点：est<MIN_ALPHA 变成 est<0.0）----------
    (
        "min_alpha_disabled",
        b"        if est < MIN_ALPHA:",
        b"        if est < 0.0:",
    ),
    # -- 冷却窗口太短（改使用点：+COOLDOWN_STEPS 变成 +8）--------------
    (
        "cooldown_too_short",
        b"                self._cooldown_until[key] = self.tick + COOLDOWN_STEPS",
        b"                self._cooldown_until[key] = self.tick + 8",
    ),
    # -- α 池化（改使用点：把 EWMA 的 0.8 衰减变成 1.0 全池化）--------
    (
        "alpha_pooled",
        b"            self._acc[key] = ALPHA_WINDOW * a + float(accepted)\n"
        b"            self._trials[key] = ALPHA_WINDOW * self._trials[key] + float(drafted)",
        b"            self._acc[key] = 1.0 * a + float(accepted)\n"
        b"            self._trials[key] = 1.0 * self._trials[key] + float(drafted)",
    ),
    # -- 域上限：CODE 8→6 ----------------------------------------------
    (
        "domain_cap_code_wrong",
        b"    if domain == int(Domain.CODE):\n        return 8",
        b"    if domain == int(Domain.CODE):\n        return 6",
    ),
    # -- 三级串联：CODE 进 4B 的 α 阈值 0.8→0.9 ------------------------
    (
        "tier_code_threshold",
        b"    if domain == int(Domain.CODE) and alpha >= 0.8:",
        b"    if domain == int(Domain.CODE) and alpha >= 0.9:",
    ),
    # -- n-gram：同频取大 id（把 tok < best_tok 翻成 tok > best_tok）---
    (
        "ngram_freq_tie_high_id",
        # P10：同频决胜改用 have_best 标志（不再拿 -1 当哨兵），锚点随之同步，语义不变。
        b"                                if cnt > best_cnt or (cnt == best_cnt and (not have_best or tok < best_tok)):",
        b"                                if cnt > best_cnt or (cnt == best_cnt and (not have_best or tok > best_tok)):",
    ),
    # -- n-gram：退化为只看 unigram（hi 从 order 起改成恒 1）---------
    (
        "ngram_shortest_suffix_first",
        b"            hit: bool = false\n            hi: int = self.order",
        b"            hit: bool = false\n            hi: int = 1",
    ),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_test() -> tuple[int, int, str]:
    """返回 (pass, fail, 原始输出)。解析 '---- pass=N fail=M'。"""
    env = dict(os.environ)  # 继承完整环境（Aether 需 TEMP/LOCALAPPDATA 建缓存目录）
    env["AETHER_LIB"] = ENV_LIB
    proc = subprocess.run(
        [AETHER, "run", str(TEST)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT.parent),
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    p = f = -1
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("---- pass="):
            for tok in line[len("---- "):].split():
                if tok.startswith("pass="):
                    p = int(tok[5:])
                elif tok.startswith("fail="):
                    f = int(tok[5:])
    return p, f, out


def main() -> None:
    original = TARGET.read_bytes()
    original_hash = sha(TARGET)

    # 基线：必须全绿
    p, f, out = run_test()
    print(f"[baseline] pass={p} fail={f}")
    if f != 0 or p <= 0:
        print("基线不是全绿，变异测试无意义，退出。")
        print(out)
        sys.exit(2)

    results = []
    try:
        for name, old, new in MUTATIONS:
            if old not in original:
                print(f"[!] 变异 {name} 的原文片段未找到，跳过（需同步脚本）")
                results.append((name, "SKIP", -1))
                continue
            mutated = original.replace(old, new, 1)
            TARGET.write_bytes(mutated)
            try:
                mp, mf, mout = run_test()
            finally:
                TARGET.write_bytes(original)

            if mp < 0:
                status = "COMPILE_ERR"
                print(f"[{name}] 无汇总行（可能编译失败）")
                tail = "\n".join(mout.splitlines()[-3:])
                print("    " + tail.replace("\n", "\n    "))
                results.append((name, status, -1))
                continue

            detected = mf > 0
            status = "DETECTED" if detected else "MISSED"
            print(f"[{name}] pass={mp} fail={mf} -> {status}")
            results.append((name, status, mf))
    finally:
        TARGET.write_bytes(original)

    if sha(TARGET) != original_hash:
        print("!!! 恢复后哈希不一致，请手动检查 draft_policy.ae")
        sys.exit(3)

    print("\n==== 变异测试汇总 ====")
    detected = 0
    total = 0
    for name, status, mf in results:
        if status in ("DETECTED", "COMPILE_ERR"):
            detected += 1
            total += 1
        elif status == "MISSED":
            total += 1
        print(f"  {name:34s} {status}")
    print(f"\n命中 {detected} / 有效变异 {total}")

    if detected != total:
        print("存在未被发现的变异——断言判别力不足。")
        sys.exit(1)
    print("全部变异均被捕获（含编译期拒绝），断言判别力合格。")


if __name__ == "__main__":
    main()
