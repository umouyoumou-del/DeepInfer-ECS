"""engine_type.ae 的变异测试：证明 test_engine_type.ae 的断言有判别力。

同 mutation_check_span_index.py 的做法：逐条注入语义变异，跑测试必须 fail>0，
跑完用二进制恢复原文并校验哈希（避免 Windows 文本模式把 LF 转 CRLF）。
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # aether/
TARGET = ROOT / "engine" / "engine_type.ae"
TEST = ROOT / "engine" / "test_engine_type.ae"
# 与 run_tests.sh 同一套：环境变量优先，缺省落到 ~/aether（Windows 上用 AETHER_BIN 指向 aether.exe）。
AETHER = os.environ.get("AETHER_BIN") or os.path.expanduser("~/aether/bin/aether")
ENV_LIB = os.environ.get("AETHER_LIB") or os.path.expanduser("~/aether/assets/lib")


MUTATIONS = [
    (
        "zero_overhead_drops_completion",
        b'        return self.name == "NORMAL" or self.name == "COMPLETION"',
        b'        return self.name == "NORMAL"',
    ),
    (
        "str_prefix_missing_dot",
        b'        return "EngineType." + self.name',
        b'        return "EngineType" + self.name',
    ),
    (
        "repr_missing_close",
        b'        return "<EngineType." + self.name + ": " + str(self.value) + ">"',
        b'        return "<EngineType." + self.name + ": " + str(self.value)',
    ),
    (
        "value_error_message_changed",
        b'    raise ValueError(str(value) + " is not a valid EngineType")',
        b'    raise ValueError(str(value) + " is invalid")',
    ),
    (
        "eq_always_true",
        b"        return self.name == other.name and self.value == other.value",
        b"        return true",
    ),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_test() -> tuple[int, int, str]:
    env = dict(os.environ)
    env["AETHER_LIB"] = ENV_LIB
    proc = subprocess.run(
        [AETHER, "run", str(TEST)], capture_output=True, text=True, env=env, cwd=str(ROOT)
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

    p, f, out = run_test()
    print(f"[baseline] pass={p} fail={f}")
    if f != 0 or p <= 0:
        print("基线不是全绿，退出。")
        print(out)
        sys.exit(2)

    results = []
    try:
        for name, old, new in MUTATIONS:
            if old not in original:
                print(f"[!] 变异 {name} 片段未找到，跳过")
                results.append((name, "SKIP"))
                continue
            TARGET.write_bytes(original.replace(old, new, 1))
            try:
                mp, mf, mout = run_test()
            finally:
                TARGET.write_bytes(original)
            if mp < 0:
                print(f"[{name}] 编译失败（视为被捕获）")
                results.append((name, "COMPILE_ERR"))
                continue
            status = "DETECTED" if mf > 0 else "MISSED"
            print(f"[{name}] pass={mp} fail={mf} -> {status}")
            results.append((name, status))
    finally:
        TARGET.write_bytes(original)

    if sha(TARGET) != original_hash:
        print("!!! 恢复后哈希不一致")
        sys.exit(3)

    print("\n==== 变异测试汇总 ====")
    detected = sum(1 for _, s in results if s in ("DETECTED", "COMPILE_ERR"))
    total = sum(1 for _, s in results if s != "SKIP")
    for name, status in results:
        print(f"  {name:34s} {status}")
    print(f"\n命中 {detected} / 有效变异 {total}")
    if detected != total:
        print("存在未被发现的变异。")
        sys.exit(1)
    print("全部变异均被捕获，断言判别力合格。")


if __name__ == "__main__":
    main()
