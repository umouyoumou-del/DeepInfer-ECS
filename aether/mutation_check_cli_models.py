"""cli/models 的常驻变异检验（P13）。

每条变异是一处「应被 test_cli_models.ae 发现」的改错，按断言标签的**段**判定：标签是
``<用例名>.<方面>``，段取 ``<函数组>.<方面>``——函数组是用例名在第一个 ``:`` / ``[`` 之前的部分
（cache_* 统一记作 cache），方面是 ``result`` / ``printed`` / ``hf_endpoint``；``const.*`` 记作 ``const``。
「打印了什么」「HF_ENDPOINT 有没有被写」是独立的可观测面，所以单列成段：有的变异只动其中一面。

* ``must``：这些段**每一段**都至少要红一条；``may``：红的段必须全部落在这里。
* 两组集合由「哪些用例的输入走到被改的分支」推出（夹具与用例见 oracle_cli_models.py），**不来自实测**。

其中 3 条把原版的怪行为「修好」：缓存过滤只看相对路径、rglob 跟随符号链接、只看 config.json 就算 meta 齐全。
它们必须红：本轮复刻的是原版，不是「更合理的版本」。

会写源文件，自带三件套（落盘备份 / 哨兵 / sha256），同 mutation_check_model_probe.py。

用法::

    python3 mutation_check_cli_models.py      # 退出码 = 判定不通过的变异数
"""

from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent             # aether/
TEST = HERE / "test_cli_models.ae"
TARGETS = {"cli/models.ae": HERE / "cli" / "models.ae"}
AETHER = os.environ.get("AETHER_BIN") or os.path.expanduser("~/aether/bin/aether")
ENV_LIB = os.environ.get("AETHER_LIB") or os.path.expanduser("~/aether/assets/lib")


def all3(group: str) -> set:
    return {group + ".result", group + ".printed", group + ".hf_endpoint"}


T = "cli/models.ae"
# (名字, 目标, [(锚点, 替换)], must, may, 说明)
MUTATIONS = [
    ("cm_preset_no_lower", T,
     [("    lowered = text.lower()\n", "    lowered = text\n")],
     {"preset_for.result"} | all3("resolve"), {"preset_for.result"} | all3("resolve"),
     "预设匹配不再小写化：CODER / Chat / 混合大小写的仓库名与文件名认不出（resolve 的 chat 文件与按仓库名认预设两条）"),
    ("cm_parse_hf_no_default", T,
     [('    if quant == "":\n        quant = DEFAULT_QUANT\n', "")],
     {"parse_hf.result", "resolve.result"}, {"parse_hf.result", "resolve.result"},
     "缺省量化不补 Q4_K_M：空 tag 匹配所有 GGUF，缓存里更短的 Q8_0 胜出"),
    ("cm_matching_shards_allowed", T,
     [('        if low.endswith(".gguf") and low.contains(tag) and not low.contains("-of-"):',
       '        if low.endswith(".gguf") and low.contains(tag):')],
     {"matching.result", "pick.result"} | all3("download_gguf"), {"matching.result", "pick.result"} | all3("download_gguf"),
     "分片文件也算单文件 GGUF：shards 列表与缓存里的 org/sharded"),
    ("cm_matching_longest_first", T,
     [("    return sorted(out, key=(n) => len(n))", "    return sorted(out, key=(n) => 0 - len(n))")],
     {"matching.result", "pick.result", "download_gguf.result", "resolve.result"},
     {"matching.result", "pick.result", "download_gguf.result", "resolve.result"},
     "最长的名字排前：org/nested 选到 sub/deeper/…，hf_repo_quant 的 gguf 与 title 跟着变"),
    ("cm_pick_full_paths", T,
     [('                found_set.add(name[name.rfind("/") + 1:])', "                found_set.add(name)")],
     {"pick.result"}, {"pick.result"},
     "报错列表写全路径而不是文件名：mixed / other_quants 里带目录的名字"),
    ("cm_pick_no_gguf_text", T,
     [('            listing = "no GGUF files"', '            listing = "none"')],
     {"pick.result"}, {"pick.result"}, "没有 GGUF 时的文案：empty / no_gguf 列表"),
    ("cm_mirror_no_env_write", T,
     [('    os.setenv("HF_ENDPOINT", MIRROR)\n', "")],
     {"download_gguf.hf_endpoint", "download_meta.hf_endpoint", "resolve.hf_endpoint"},
     {"download_gguf.hf_endpoint", "download_meta.hf_endpoint", "resolve.hf_endpoint"},
     "换镜像时不写 HF_ENDPOINT（提示照打、报错里的 endpoint 照旧是镜像）"),
    ("cm_mirror_ignores_env", T,
     [('    if current != null and current != "":\n        return current\n', "")],
     all3("download_gguf") | all3("download_meta"), all3("download_gguf") | all3("download_meta"),
     "无视已设的 HF_ENDPOINT：预设了 https://example.invalid 的两条下载用例改去探测、换镜像（resolve 的用例都没预设）"),
    # resolve.hf_endpoint 不在这一条里：hf_default_root_quirk 原来在下载 GGUF 时换镜像，变异后 GGUF 命中、改在下载
    # meta 时换镜像——两边跑完 HF_ENDPOINT 都是镜像（首跑时写进了 must，实测不红，追查出的就是这一点）。
    ("cm_cache_filter_relative", T,
     [('            if not _has_part(pypath.join(target, rel), ".cache"):', '            if not _has_part(rel, ".cache"):')],
     all3("download_gguf") | {"resolve.result", "resolve.printed"},
     all3("download_gguf") | {"resolve.result", "resolve.printed"},
     "「修好」原版的怪行为：只在相对路径里找 .cache——缺省缓存根（~/.cache/deepinfer）下的 GGUF 变成能命中"),
    ("cm_rglob_follow_links", T,
     [("            if os.is_dir(full) and not os.path.islink(full):", "            if os.is_dir(full):")],
     all3("download_gguf"), all3("download_gguf"),
     "「修好」rglob：跟随符号链接目录——org/linked 的 lnk/s-Q4_0.gguf 变成命中"),
    ("cm_rglob_skip_hidden", T,
     [('            if n.endswith(".gguf"):\n', '            if n.endswith(".gguf") and not n.startswith("."):\n')],
     {"download_gguf.result", "resolve.result"}, {"download_gguf.result", "resolve.result"},
     "rglob 跳过点文件（pathlib 不跳）：org/nested 改选 sub/deeper/n-IQ4_XS.gguf"),
    ("cm_rglob_files_only", T,
     [('            if n.endswith(".gguf"):\n', '            if n.endswith(".gguf") and os.is_file(here + "/" + n):\n')],
     all3("download_gguf") | all3("resolve"), all3("download_gguf") | all3("resolve"),
     "rglob 只要文件（pathlib 也给目录）：org/dirnamed 的 d-q6_k.gguf 目录不再命中"),
    ("cm_meta_config_only", T,
     [("    for name in META_FILES:\n        if not os.is_file", "    for name in META_FILES[:1]:\n        if not os.is_file")],
     all3("download_meta") | all3("resolve"), all3("download_meta") | all3("resolve"),
     "「修好」meta 齐全的判据为只看 config.json：org/partial 变成命中（model_meta_hf_offline 跟着变）"),
    ("cm_meta_no_progress_line", T,
     [('    _emit("config and tokenizer: " + repo + " -> " + target)\n', "")],
     {"download_meta.printed", "resolve.printed"}, {"download_meta.printed", "resolve.printed"},
     "不打印「config and tokenizer: …」（原版在下载失败之前就打了）"),
    ("cm_find_meta_order", T,
     [('    candidates: list[str] = [pypath.join(parent, "meta"), pypath.join(pypath.parent(parent), "meta"), parent]',
       '    candidates: list[str] = [pypath.join(pypath.parent(parent), "meta"), pypath.join(parent, "meta"), parent]')],
     {"find_meta.result", "resolve.result", "resolve.printed"}, {"find_meta.result", "resolve.result", "resolve.printed"},
     "先找上上级的 meta：local/a/b 的 GGUF 得到 a/meta（离线回退那条连打印也变）"),
    ("cm_find_meta_config_only", T,
     [(' and os.is_file(pypath.join(candidate, "tokenizer_config.json")):', ":")],
     {"find_meta.result", "resolve.result", "resolve.printed"}, {"find_meta.result", "resolve.result", "resolve.printed"},
     "meta 目录只要 config.json：local/none/meta 被认下（no_meta 不再 SystemExit、离线无 meta 不再重抛）"),
    ("cm_trained_orig_none_check", T,
     [("    if not pyvalue.truthy(value):\n        value = _get(config", "    if value == null:\n        value = _get(config")],
     {"trained.result", "resolve.result"}, {"trained.result", "resolve.result"},
     "`or` 写成 is None：original_max_position_embeddings 为 0 时不再落到 max_position_embeddings（local/s 的配置也是）"),
    ("cm_trained_scaling_none_check", T,
     [("    if not pyvalue.truthy(scaling_raw):", "    if scaling_raw == null:")],
     {"trained.result"}, {"trained.result"},
     "`rope_scaling or {}` 写成 is None：rope_scaling 为 False 的配置变成 AttributeError"),
    ("cm_trained_default", T,
     [("            value = 4096\n", "            value = 2048\n")],
     {"trained.result", "resolve.result"}, {"trained.result", "resolve.result"},
     "缺省 4096 写成 2048：tl_zero / tl_none 与 meta 为 local/p/meta 的两条 resolve"),
    ("cm_resolve_default_chat", T,
     [('        hf_spec = "coder"\n', '        hf_spec = "chat"\n')],
     all3("resolve"), all3("resolve"),
     "什么都不给时缺省成 chat：缓存里没有 chat 的 GGUF，离线报错并换镜像"),
    ("cm_resolve_offline_wrong_error", T,
     [("            if found == null:\n                raise e\n",
       '            if found == null:\n                raise DownloadError("mutated: " + e.message)\n')],
     {"resolve.result"}, {"resolve.result"}, "离线且本地也没有 meta 时，重抛的不是原来那个 DownloadError"),
    ("cm_resolve_title_name", T,
     [("    title = pypath.stem(gguf)\n", "    title = pypath.name(gguf)\n")],
     {"resolve.result"}, {"resolve.result"}, "没有预设时标题用文件名而不是 stem"),
    ("cm_resolve_no_expanduser", T,
     [('        gguf = _expanduser(model ?? "")\n', '        gguf = pypath.normalize(model ?? "")\n')],
     {"resolve.result"}, {"resolve.result"}, "-m 的路径不展开 ~：两条 ~/ 用例变成「model file not found」"),
    ("cm_cache_ignores_env", T,
     [('    if env != null and env != "":\n        return pypath.normalize(env)\n', "")],
     {"cache.result"} | all3("download_gguf") | all3("download_meta") | all3("resolve"),
     {"cache.result"} | all3("download_gguf") | all3("download_meta") | all3("resolve"),
     "不看 DEEPINFER_CACHE：一律落到 ~/.cache/deepinfer（那里又被 .cache 过滤吃掉）"),
    ("cm_home_empty_dot", T,
     [('    if trimmed == "":\n        return "/"\n', '    if trimmed == "":\n        return "."\n')],
     {"cache.result"}, {"cache.result"}, "HOME 为空时当成当前目录（Python 是根目录 /）"),
    ("cm_download_error_type_only", T,
     [("        detail = text.splitlines()[0]\n", "        detail = type_name(e)\n")],
     {"download_gguf.result", "download_meta.result", "resolve.result"},
     {"download_gguf.result", "download_meta.result", "resolve.result"},
     "DownloadError 的明细只写异常类型名，丢掉第一行文本"),
]

FAIL_RE = re.compile(r"^FAIL (.+)$", re.MULTILINE)
COUNT_RE = re.compile(r"^---- pass=(\d+) fail=(\d+)$", re.MULTILINE)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def section(label: str) -> str:
    if label.startswith("const."):
        return "const"
    name, aspect = label.rsplit(".", 1)
    group = re.split(r"[:\[]", name, maxsplit=1)[0]
    if group.startswith("cache_"):
        group = "cache"
    return group + "." + aspect


def run_test():
    env = dict(os.environ)
    env["AETHER_LIB"] = ENV_LIB
    proc = subprocess.run([AETHER, "run", str(TEST)], cwd=str(HERE), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    m = COUNT_RE.search(out)
    if m is None:
        return None, None, FAIL_RE.findall(out), out
    return int(m.group(1)), int(m.group(2)), FAIL_RE.findall(out), out


def main() -> int:
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    for name, path in TARGETS.items():
        backup = path.with_name(path.name + ".orig")
        if backup.exists():
            path.write_bytes(backup.read_bytes())
            print(f"!! 发现上次运行残留的备份 {backup}，已用它还原 {name} 后再继续。")
    pristine = {name: path.read_bytes() for name, path in TARGETS.items()}
    hashes = {name: sha(data) for name, data in pristine.items()}
    for mid, target, pairs, must, may, _note in MUTATIONS:
        if not must <= may:
            print(f"!! [{mid}] must 不是 may 的子集，声明写错了")
            return 5
        for old, _new in pairs:
            hits = pristine[target].count(old.encode("utf-8"))
            if hits != 1:
                print(f"!! [{mid}] 锚点在 {target} 里出现 {hits} 次（应为 1 次），脚本需与实现同步：{old!r}")
                return 5
    p, f, _fails, out = run_test()
    print(f"[基线] pass={p} fail={f}")
    if p is None or f != 0 or p <= 0:
        print("基线不是全绿，变异检验没有判定力，中止。")
        print(out[-2000:])
        return 2
    for name, path in TARGETS.items():
        path.with_name(path.name + ".orig").write_bytes(pristine[name])
    results = []
    for mid, target, pairs, must, may, _note in MUTATIONS:
        path = TARGETS[target]
        mutated = pristine[target]
        for old, new in pairs:
            mutated = mutated.replace(old.encode("utf-8"), new.encode("utf-8"), 1)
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
            results.append((mid, "INVALID", {}, must))
            continue
        counts: dict = {}
        for label in mfails:
            counts[section(label)] = counts.get(section(label), 0) + 1
        hit = set(counts)
        extra, missing = hit - may, must - hit
        verdict = "PASS" if mf > 0 and not extra and not missing else "FAIL"
        print(f"[{mid}] pass={mp} fail={mf} 段={dict(sorted(counts.items()))} -> {verdict}", flush=True)
        if missing:
            print(f"    少红（该语义没覆盖）：{sorted(missing)}")
        if extra:
            print(f"    多红（隐藏耦合）：{sorted(extra)}")
        results.append((mid, verdict, counts, must))
    for name, path in TARGETS.items():
        if sha(path.read_bytes()) != hashes[name]:
            print(f"!! {name} 未能还原；备份保留在 {path}.orig")
            return 3
        path.with_name(path.name + ".orig").unlink()
    print(f"\n{len(TARGETS)} 个目标文件均已还原（sha256 与改前一致），落盘备份已删除。")
    p, f, _fails, _out = run_test()
    print(f"[复跑] pass={p} fail={f}")
    if f != 0:
        print("!! 还原后不再全绿")
        return 4
    print("\n==== 变异检验汇总（判据：fail>0、红段 ⊇ must、红段 ⊆ may）====")
    bad = 0
    for mid, verdict, counts, must in results:
        bad += verdict != "PASS"
        print(f"  {mid:32s} {verdict:7s} fail={sum(counts.values()):<4d} must={','.join(sorted(must))}")
    print(f"\n通过 {len(results) - bad} / {len(results)}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
