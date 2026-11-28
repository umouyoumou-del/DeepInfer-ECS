#!/usr/bin/env bash
# DeepInfer-ECS / Aether 侧全量回归。
#
# 用法：
#   ./run_tests.sh              # 跑全部
#   ./run_tests.sh moe ecs      # 只跑名字里含 moe 或 ecs 的目录
#   AETHER_BIN=/path/to/aether ./run_tests.sh    # 换一个编译器（Windows 上指向 aether.exe）
#
# 所有测试都从本脚本所在目录启动，每个脚本自行用 sys.argv[0] 定位基准 JSON，
# 因此不依赖 cwd。汇总行的统一格式是 "---- pass=N fail=M"。

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AETHER_BIN="${AETHER_BIN:-$HOME/aether/bin/aether}"
# 0.3.0 的标准库经 //go:embed 编进二进制，源码里已没有任何地方读 AETHER_LIB；
# 保留这一行只为兼容早期版本的二进制。
export AETHER_LIB="${AETHER_LIB:-$HOME/aether/assets/lib}"

if [ ! -x "$AETHER_BIN" ]; then
    echo "找不到可执行的 aether：$AETHER_BIN（用 AETHER_BIN=/path/to/aether ./run_tests.sh 指定）" >&2
    exit 1
fi

cd "$ROOT" || exit 1

# 收集测试脚本（跳过 _probe_*、oracle_* 等非测试文件）
filters=("$@")
nfilters=$#
declare -a files=()
while IFS= read -r f; do
    if [ "$nfilters" -gt 0 ]; then
        keep=0
        for pat in "${filters[@]}"; do
            case "$f" in *"$pat"*) keep=1 ;; esac
        done
        [ "$keep" -eq 1 ] || continue
    fi
    files+=("$f")
done < <(find . -name 'test_*.ae' -not -path './.git/*' | sort)

if [ "${#files[@]}" -eq 0 ]; then
    echo "没有找到匹配的 test_*.ae"
    exit 1
fi

total_pass=0
total_fail=0
declare -a bad=()

for f in "${files[@]}"; do
    rel="${f#./}"
    out="$("$AETHER_BIN" run "$rel" 2>&1)"
    rc=$?
    summary="$(printf '%s\n' "$out" | grep -E '^---- pass=[0-9]+ fail=[0-9]+$' | tail -1)"

    if [ -z "$summary" ]; then
        printf '%-38s !! 无汇总行（退出码 %d）\n' "$rel" "$rc"
        printf '%s\n' "$out" | tail -6 | sed 's/^/      /'
        bad+=("$rel")
        continue
    fi

    p="$(printf '%s' "$summary" | sed -E 's/.*pass=([0-9]+).*/\1/')"
    q="$(printf '%s' "$summary" | sed -E 's/.*fail=([0-9]+).*/\1/')"
    total_pass=$((total_pass + p))
    total_fail=$((total_fail + q))

    if [ "$q" -eq 0 ] && [ "$rc" -eq 0 ]; then
        printf '%-38s ---- pass=%s fail=%s\n' "$rel" "$p" "$q"
    else
        printf '%-38s !! pass=%s fail=%s (退出码 %d)\n' "$rel" "$p" "$q" "$rc"
        printf '%s\n' "$out" | grep -E '^FAIL' | head -10 | sed 's/^/      /'
        bad+=("$rel")
    fi
done

echo
echo "=============================================="
printf '脚本 %d 个，断言合计 pass=%d fail=%d\n' "${#files[@]}" "$total_pass" "$total_fail"
if [ "${#bad[@]}" -gt 0 ]; then
    echo "失败脚本：${bad[*]}"
    exit 1
fi
echo "全部通过"
