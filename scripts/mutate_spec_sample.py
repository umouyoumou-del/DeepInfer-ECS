"""变异检验：故意改坏 spec_sample，确认用例能抓到。

用例全绿只说明"当前实现在当前用例下没暴露问题"，不说明用例本身有效。
这里注入 6 类会**静默出错**的变异，每一个都必须让至少一条用例失败；
活下来的变异说明对应用例是摆设。

用法：python scripts/mutate_spec_sample.py
"""

from __future__ import annotations

import atexit
import signal
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "deepinfer" / "engine" / "spec_sample.py"
# 恢复副本单独放一个后缀，**只在脚本正常结束或异常退出时删除**。
# 上一版用了 with_suffix(".py.mutation-backup") 并在基线失败时 unlink，
# 结果 SIGTERM 之后主文件留着变异、备份已被第二次运行覆盖并删掉。
SOURCE_OF_TRUTH = TARGET.with_name(TARGET.name + ".orig")
TEST = "tests/engine/test_spec_sample.py"
PYTHON = sys.executable


def _restore() -> None:
    """把主文件从恢复副本还原。可重入，SIGTERM 时也会被调用。"""

    if SOURCE_OF_TRUTH.exists():
        TARGET.write_text(SOURCE_OF_TRUTH.read_text(encoding="utf-8"), encoding="utf-8")
        SOURCE_OF_TRUTH.unlink()


atexit.register(_restore)


def _install_signal_handlers() -> None:
    def _handler(signum, _frame):  # noqa: ANN001
        _restore()
        raise SystemExit(128 + signum)

    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        candidate = getattr(signal, name, None)
        if candidate is None:
            continue
        try:
            signal.signal(candidate, _handler)
        except (OSError, ValueError):
            pass


def _recover_from_previous_run() -> bool:
    """上次运行被强杀（SIGKILL / 断电）时，先把源文件拉回已知正确状态。"""

    if not SOURCE_OF_TRUTH.exists():
        return False
    saved = SOURCE_OF_TRUTH.read_text(encoding="utf-8")
    if TARGET.read_text(encoding="utf-8") != saved:
        TARGET.write_text(saved, encoding="utf-8")
        SOURCE_OF_TRUTH.unlink()
        return True
    SOURCE_OF_TRUTH.unlink()
    return False

# (名称, 原文, 替换, 预期抓它的用例关键词, 是否等价变异)
#
# 等价变异：改完行为与原文完全一致，任何用例都不可能抓到。留着是为了说明
# "这条没被杀不是用例漏了"，而不是从列表里悄悄删掉当成 6/6。
MUTATIONS: list[tuple[str, str, str, str, bool]] = [
    (
        "双分布当单分布（接受概率用 p_d 而非 p_d/q_d）",
        "accept_probability = float(p[token].item()) / q_token",
        "accept_probability = float(p[token].item())",
        "unbiased",
        False,
    ),
    (
        "残差用 p 而非 clamp(p - q)",
        "residual = torch.clamp(p - q, min=0.0)",
        "residual = p.clone()",
        "unbiased",
        False,
    ),
    (
        "残差不归一化",
        "tokens.append(int(rng.categorical(residual / total)))",
        "tokens.append(int(rng.categorical(residual)))",
        "unbiased",
        False,
    ),
    (
        "接受判定取反",
        "        if rng.uniform() < accept_probability:\n"
        "            tokens.append(token)\n"
        "            accepted += 1\n"
        "            continue\n"
        "        residual = torch.clamp(p - q, min=0.0)",
        "        if rng.uniform() >= accept_probability:\n"
        "            tokens.append(token)\n"
        "            accepted += 1\n"
        "            continue\n"
        "        residual = torch.clamp(p - q, min=0.0)",
        "unbiased",
        False,
    ),
    (
        "q_d = 0 时仍允许接受",
        "        if q_token <= 0.0:\n            accept_probability = 0.0",
        "        if q_token <= 0.0:\n            accept_probability = 1.0",
        "outside_draft_support",
        False,
    ),
    (
        "去掉接受概率上限（p/q > 1 时永远接受）",
        "            accept_probability = float(p[token].item()) / q_token\n"
        "            if accept_probability > 1.0:\n"
        "                accept_probability = 1.0",
        "            accept_probability = float(p[token].item()) / q_token",
        # uniform() ∈ [0,1) 恒小于任何 >1 的值，clamp 与否行为一致：
        # 这不是用例漏了，是这条变异根本不改变行为。
        "unbiased",
        True,
    ),
    (
        "draft_probs 缺位时退化成 δ",
        "        if position >= len(draft_probs):\n"
        "            # 没有 q 就无法做双分布判定。这里**不能**退化成 δ（那是另一种算法），\n"
        "            # 停手让调用方自己决定。\n"
        "            break",
        "        if position >= len(draft_probs):\n"
        "            draft_probs = list(draft_probs) + [\n"
        "                torch.zeros_like(target_probs[position]).scatter_(\n"
        "                    0, torch.tensor([int(draft[position])]), 1.0\n"
        "                )\n"
        "            ]",
        "missing_draft_probs",
        False,
    ),
    (
        "停手后仍补 bonus（for-else 变无条件）",
        "    else:\n        # 同 sample_chain",
        "    if True:\n        # 同 sample_chain",
        "missing_draft_probs",
        False,
    ),
]


def run_tests(keyword: str | None = None) -> tuple[bool, str]:
    command = [PYTHON, "-m", "pytest", TEST, "-q", "--no-header", "-x"]
    if keyword:
        command.extend(["-k", keyword])
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0, completed.stdout + completed.stderr


def main() -> int:
    _install_signal_handlers()
    if _recover_from_previous_run():
        print("检测到上次运行残留的变异，已恢复源文件")

    if "if True:" in TARGET.read_text(encoding="utf-8"):
        print("源文件本身就带着变异残骸，先人工确认再跑。")
        return 1

    original = TARGET.read_text(encoding="utf-8")
    SOURCE_OF_TRUTH.write_text(original, encoding="utf-8")

    passed, baseline = run_tests()
    if not passed:
        print("基线用例未通过，先修好再谈变异检验：")
        print(baseline[-2000:])
        SOURCE_OF_TRUTH.unlink(missing_ok=True)
        return 1
    print("基线：全部通过\n")

    survivors: list[str] = []
    equivalent: list[str] = []
    killed = 0
    try:
        for name, old, new, expected_case, is_equivalent in MUTATIONS:
            if old not in original:
                print(f"[跳过] {name}：原文未命中，变异定义需要更新")
                survivors.append(name + "（原文未命中）")
                continue
            TARGET.write_text(original.replace(old, new, 1), encoding="utf-8")
            passed, output = run_tests(expected_case)
            if passed:
                if is_equivalent:
                    print(f"[等价] {name} —— 预期存活，行为与原文一致")
                    equivalent.append(name)
                else:
                    print(f"[存活] {name} —— 用例没能抓到")
                    survivors.append(name)
            else:
                failed_names = [
                    line.split("::")[-1].split(" ")[0]
                    for line in output.splitlines()
                    if line.startswith("FAILED")
                ]
                if is_equivalent:
                    print(f"[意外] {name} 本应等价却被抓到 → {failed_names[:3]}")
                    survivors.append(name + "（等价变异被杀死，说明变异定义有误）")
                else:
                    killed += 1
                    print(f"[杀死] {name} → {failed_names[:3]}")
    finally:
        _restore()

    real = [m for m in MUTATIONS if not m[4]]
    print()
    print(f"非等价变异 {killed}/{len(real)} 被杀死，等价变异 {len(equivalent)} 条按预期存活。")
    if survivors:
        print("有变异存活，用例需要补强：")
        for name in survivors:
            print("  -", name)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
