"""span_index.ae 的变异测试：证明 test_span_index.ae 的断言有判别力。

做法（与 P3 的 mutation_check.py 同思路）：
  对 ``moe/span_index.ae`` 逐条注入一个「语义上应该被抓到」的小变异，
  把变异体临时写回原路径，跑 ``moe/test_span_index.ae``，要求 fail>0；
  跑完恢复原文。任何一条变异若仍 fail=0，说明对应断言形同虚设。

要点：
  * 全程用**二进制**读写，避免 Windows 下文本模式把 LF 转成 CRLF 污染源文件。
  * 每条变异都基于原始字节做一次替换，互不叠加；结束必恢复并校验哈希。
  * 只收「语义等价性可判」的变异；已知的等价死代码（如 search 里的
    ``score>0`` 过滤——候选必然命中 query，score 恒 >0）不纳入，否则会误判。
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "span_index.ae"
TEST = ROOT / "test_span_index.ae"
# 与 run_tests.sh 同一套：环境变量优先，缺省落到 ~/aether（Windows 上用 AETHER_BIN 指向 aether.exe）。
AETHER = os.environ.get("AETHER_BIN") or os.path.expanduser("~/aether/bin/aether")
ENV_LIB = os.environ.get("AETHER_LIB") or os.path.expanduser("~/aether/assets/lib")


# (名字, 原文片段, 变异后片段) —— 每条都是一处「应被断言发现」的改动。
# 片段用 bytes，避免任何编码/换行层面的意外。
MUTATIONS = [
    (
        "score_no_normalization",
        b"        denom = span.length\n        if denom < 1:\n            denom = 1\n        return float(hits) / float(denom)",
        b"        return float(hits)",
    ),
    (
        "tie_break_descending",
        b"ordered = sorted(scored, key=s => (0.0 - s[0], s[1]))",
        b"ordered = sorted(scored, key=s => (0.0 - s[0], 0 - s[1]))",
    ),
    (
        "error_message_changed",
        b'raise ValueError("span_size must be positive")',
        b'raise ValueError("span_size must be > 0")',
    ),
    (
        "provenance_sink_index",
        b'provenance.append(("sink", -1))',
        b'provenance.append(("sink", 0))',
    ),
    (
        "top_k_off_by_one",
        b"            if taken >= top_k:\n                break",
        b"            if taken > top_k:\n                break",
    ),
    (
        "assemble_sink_token_offset",
        b"    for token in sink:\n        tokens.append(token)\n        provenance.append((\"sink\", -1))",
        b"    for token in sink:\n        tokens.append(token + 1000)\n        provenance.append((\"sink\", -1))",
    ),
    (
        "positions_start_at_one",
        b"    pos = 0\n    while pos < len(tokens):\n        positions.append(pos)\n        pos += 1",
        b"    pos = 1\n    while pos <= len(tokens):\n        positions.append(pos)\n        pos += 1",
    ),
    (
        "span_length_recorded_as_one",
        b"            self._lengths[span_id] = len(piece)",
        b"            self._lengths[span_id] = 1",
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
        print("!!! 恢复后哈希不一致，请手动检查 span_index.ae")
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
        print(f"  {name:30s} {status}")
    print(f"\n命中 {detected} / 有效变异 {total}")

    if detected != total:
        print("存在未被发现的变异——断言判别力不足。")
        sys.exit(1)
    print("全部变异均被捕获（含编译期拒绝），断言判别力合格。")


if __name__ == "__main__":
    main()
