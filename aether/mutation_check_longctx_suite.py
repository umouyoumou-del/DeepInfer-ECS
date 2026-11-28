"""longctx_suite（连同 moe/latent_reread 的 final_answer）的常驻变异检验（P12）。

每条变异是一处「应被 test_longctx_suite.ae 发现」的改错，按断言标签的**段**判定（``section()``）：
``const`` / ``header`` / ``hash`` / ``haystack`` / ``line_start`` / ``doc`` / ``final_answer``，
``suite.counts`` / ``suite.needles`` / ``suite.questions``，``score.questions``，``score.<题型>``（MK / MV / MQ / VT / 2H）。

* ``must``：这些段**每一段**都至少要红一条——少了说明该语义没有被断言覆盖；
* ``may`` ：红的段必须全部落在这里——多了说明测试有隐藏耦合。

两组集合由「哪些用例的输入走到被改的分支」推出，写在每条变异旁边，**不来自实测**。推导用到的输入事实
（哪条答案带全角数字、哪个文档的正文长度为负、合成文本里有哪些合并片段……）都能在 oracle_longctx_suite.py
里逐条核对。其中 3 条把 P12 补库要对齐的 Python 语义原样放回 ASCII 版（\\w、\\d、lower() 不展开 U+0130）。

会写源文件，所以自带三件套（PORTING_STATUS §二 P8 坑位第 3 条）：落盘备份 ``<目标>.orig``（残留则先还原）、
哨兵（每个锚点在目标里恰好出现一次，否则一个文件都不动）、每次还原后比 sha256。SIGTERM 转 ``SystemExit``。

用法::

    python3 mutation_check_longctx_suite.py      # 退出码 = 判定不通过的变异数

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

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent             # aether/
TEST = HERE / "test_longctx_suite.ae"
TARGETS = {"longctx_suite.ae": HERE / "longctx_suite.ae", "moe/latent_reread.ae": HERE / "moe" / "latent_reread.ae"}
AETHER = os.environ.get("AETHER_BIN") or os.path.expanduser("~/aether/bin/aether")
ENV_LIB = os.environ.get("AETHER_LIB") or os.path.expanduser("~/aether/assets/lib")

CODES = {"score.MK", "score.MV", "score.MQ", "score.2H"}     # 按 7 位数字打分的四种题
SUITE = {"suite.needles", "doc"}                            # 只改针（深度 / 文本）的变异：题面不变

# (名字, 目标文件, [(锚点, 替换), ...], must, may, 说明)
MUTATIONS = [
    # ------------------------------------------------------------------ build_suite
    ("lc_rng_seed_off", "longctx_suite.ae",
     [("        self.rng = random.Random(seed)", "        self.rng = random.Random(seed + 1)")],
     {"suite.needles", "suite.questions", "doc", "score.questions", "score.MK", "score.MV", "score.MQ", "score.VT",
      "score.2H"},
     {"suite.needles", "suite.questions", "doc", "score.questions", "score.MK", "score.MV", "score.MQ", "score.VT",
      "score.2H"},
     "种子错一位：全部编号 / 名字 / 深度都变；打分段靠 oracle 用原题期望值拼的附加答案变红（每种题至少一条）"),
    ("lc_name_len4", "longctx_suite.ae",
     [("            while i < 5:", "            while i < 4:")],
     {"suite.needles", "suite.questions", "doc", "score.questions", "score.VT", "score.2H"},
     {"suite.needles", "suite.questions", "doc", "score.questions", "score.VT", "score.2H"},
     "VT 变量名 4 个字母：VT 的针与题、其后随机流里的 2H 编号都变；MK / MV / MQ 的编号先于 VT 生成，不变"),
    ("lc_depth_formula", "longctx_suite.ae",
     [("float(n - 1)", "float(n)")], SUITE, SUITE,
     "深度公式分母写成 n：只动针的 depth（题面不含深度）与据此切出的文档"),
    ("lc_round_digits", "longctx_suite.ae",
     [("round(depths[i], 4)", "round(depths[i], 3)")], SUITE, SUITE,
     "深度只保留 3 位小数"),
    ("lc_no_shuffle", "longctx_suite.ae",
     [("    b.rng.shuffle(depths)\n", "    pass\n")], SUITE, SUITE,
     "不洗牌：针按生成顺序铺开（shuffle 是最后一次用随机流，题面不变）"),
    ("lc_vt_not_sorted", "longctx_suite.ae",
     [("        link_depths = sorted(link_depths)\n", "        link_depths = link_depths\n")], SUITE, SUITE,
     "VT / VT-decoy 链不按深度重排：赋值链不再是一段程序"),
    ("lc_mq_question_text", "longctx_suite.ae",
     [('", ".join(MQ_KEYS[:len(MQ_KEYS) - 1])', '", ".join(MQ_KEYS)')],
     {"suite.questions", "score.questions"}, {"suite.questions", "score.questions"},
     "MQ 题面把最后一个键也拼进逗号列表（只改题面文字，打分不看题面）"),
    ("lc_2h_decoy_code", "longctx_suite.ae",
     [("_fmt(item.target, other, other_code)", "_fmt(item.target, other, code)")], SUITE, SUITE,
     "2H 的干扰针抄了正确编号（随机流照样前进，只有干扰针的文本变）"),
    # ------------------------------------------------------------------ haystack_tokens
    ("lc_haystack_hidden", "longctx_suite.ae",
     [('"*.py"), true)):', '"*.py"), true, true)):')], {"haystack", "doc"}, {"haystack", "doc"},
     "glob 带上 include_hidden：.hidden.py 排在 a.py 之前，第 4 个 token 起就不同"),
    ("lc_haystack_no_filter", "longctx_suite.ae",
     [('        if not path.contains("site-packages"):', "        if true:")], {"haystack", "doc"}, {"haystack", "doc"},
     "不滤 site-packages（两种路径形态都进来）"),
    ("lc_haystack_strict_utf8", "longctx_suite.ae",
     [('os.read_text(path, "utf-8", "ignore")', 'os.read_text(path, "utf-8")')], {"haystack", "doc"},
     {"haystack", "doc"}, "errors=strict：bad.py 抛 UnicodeDecodeError（不是 IOError，不被 continue 吞掉）"),
    ("lc_haystack_abs_path", "longctx_suite.ae",
     [("os.path.relpath(path, root)", "path")], {"haystack", "doc"}, {"haystack", "doc"},
     "文件头写绝对路径而不是相对路径"),
    ("lc_haystack_no_wrap", "longctx_suite.ae",
     [("        if len(body) == start:", "        if true:")], {"haystack", "doc"}, {"haystack", "doc"},
     "读完一遍就报错、不回头再读：count > 一遍长度的用例与 12000 token 的文档"),
    # doc 不在这一条的 must / may 里：变异后的正文 = 原正文 + 越界文件多读的尾巴（跨界之前的文件两边都整段
    # 加入，越界那个文件多加的只在末尾），而 build_document 只用 body[:body_length] 与 pieces[:body_length]
    # （line_start 的 cut ≤ limit ≤ length）——多读的尾巴对文档不可见，是等价变异。（第一次跑时 must 里写了
    # doc，实测不红；追查出的就是这条截断，声明按推理改正，不是照抄实测。）
    ("lc_haystack_slice", "longctx_suite.ae",
     [("ids[:count - len(body)]", "ids[:count]")], {"haystack"}, {"haystack"},
     "每个文件截 count 而不是剩余量：跨文件的 count 会超长（haystack 直接比长度与哈希）"),
    # ------------------------------------------------------------------ line_start / build_document
    ("lc_line_start_equals", "longctx_suite.ae",
     [('pieces[cut - 1].endswith("Ċ")', 'pieces[cut - 1] == "Ċ"')], {"line_start"}, {"line_start", "doc"},
     "行首判据从「片段以 Ċ 结尾」变成「片段就是 Ċ」：合成文本里的 eĊ / )Ċ 合并片段不再算行尾"),
    ("lc_line_start_limit", "longctx_suite.ae",
     [("cut + 4096", "cut + 100")], {"line_start"}, {"line_start", "doc"},
     "向后找行首最多 100 个：depth 0.001 的长片段用例本该停在 4101"),
    ("lc_cut_ties_reversed", "longctx_suite.ae",
     [("key=(c) => c[0])", "key=(c) => c[0] * 100000 - c[1])")], {"doc"}, {"doc"},
     "同一切点的针倒序插入（原版 sorted 稳定）：正文长度为负的那篇里所有切点相同"),
    ("lc_header_no_bos", "longctx_suite.ae",
     [("    out: list[int] = [tok.bos_token_id()]", "    out: list[int] = []")], {"header", "doc"},
     {"header", "doc"}, "文档头不带 BOS"),
    ("lc_hash_separator", "longctx_suite.ae",
     [('hashlib.sha256(" ".join(parts)).hexdigest()', 'hashlib.sha256(",".join(parts)).hexdigest()')],
     {"hash", "haystack", "doc"}, {"hash", "haystack", "doc"},
     "document_hash 用逗号拼（测试的摘要也调它，所以 haystack / doc 一起红）"),
    # ------------------------------------------------------------------ score
    ("lc_score_word_ascii", "longctx_suite.ae",
     [("    return ch.isalnum() or ch == '_'",
       "    return (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9') or ch == '_'")],
     {"score.VT"}, {"score.VT"},
     "Python 的 Unicode \\w 换成 ASCII：「答案ABCDE」「ABCDE答案」「²ABCDE」「ÀBCDE」各自翻转"),
    ("lc_score_digit_ascii", "longctx_suite.ae",
     [("        ok = i == 0 or not cs[i - 1].isdecimal()", "        ok = i == 0 or not (cs[i - 1] >= '0' and cs[i - 1] <= '9')"),
      ("            ok = cs[i + k].isdecimal()", "            ok = cs[i + k] >= '0' and cs[i + k] <= '9'"),
      ("            ok = not cs[i + 7].isdecimal()", "            ok = not (cs[i + 7] >= '0' and cs[i + 7] <= '9')")],
     CODES, CODES, "Python 的 Unicode \\d 换成 ASCII：阿拉伯-印度数字 / 全角数字的答案在四种编号题里翻转"),
    ("lc_score_no_lookbehind", "longctx_suite.ae",
     [("        ok = i == 0 or not cs[i - 1].isdecimal()", "        ok = true")], CODES, CODES,
     "丢掉 (?<!\\d)：8 位数的后 7 位被当成编号"),
    ("lc_score_exact_ignored", "longctx_suite.ae",
     [('(not (question["exact"] as bool) or len(extras) == 0)', "true")], {"score.MK", "score.2H"},
     {"score.MK", "score.2H"}, "exact 不生效：「全中 + 多一个编号」的附加答案在 MK / 2H 上 full 翻转"),
    ("lc_score_forbidden_ignored", "longctx_suite.ae",
     [('    if question.contains("forbidden"):', "    if false:")], {"score.VT"}, {"score.VT"},
     "VT 的干扰链名字不再判罚"),
    # ------------------------------------------------------------------ final_answer
    ("fa_find_first", "moe/latent_reread.ae",
     [('    index = text.lower().rfind("answer:")', '    index = text.lower().find("answer:")')],
     {"final_answer"} | CODES, {"final_answer"} | CODES,
     "取第一个 Answer: 而不是最后一个（两个 Answer: 的答案在编号题里多出一个编号；VT 题没有这种答案）"),
    ("fa_no_strip", "moe/latent_reread.ae",
     [('        return text[index + len("answer:"):].strip()', '        return text[index + len("answer:"):]')],
     {"final_answer"}, {"final_answer"}, "不去首尾空白（打分靠扫描，不受影响）"),
    ("fa_lower_no_expand", "moe/latent_reread.ae",
     [('    index = text.lower().rfind("answer:")', '    index = text.replace("İ", "I").lower().rfind("answer:")')],
     {"final_answer"} | CODES, {"final_answer"} | CODES,
     "lower() 不把 U+0130 展开成两个码位：「İİAnswer: 4444444」不再被原版的下标错位切掉一位"),
]

FAIL_RE = re.compile(r"^FAIL (.+)$", re.MULTILINE)
COUNT_RE = re.compile(r"^---- pass=(\d+) fail=(\d+)$", re.MULTILINE)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def section(label: str) -> str:
    if label.startswith("suite["):
        return "suite." + label.split("].", 1)[1].split()[0]
    if label.startswith("score["):
        return "score." + label[len("score["):].split(",", 1)[0]
    if label.startswith("score."):
        return "score.questions"
    if label.startswith("const."):
        return "const"
    return re.split(r"[\[ .]", label, maxsplit=1)[0]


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
        print(f"  {mid:28s} {verdict:7s} fail={sum(counts.values()):<4d} must={','.join(sorted(must))}")
    print(f"\n通过 {len(results) - bad} / {len(results)}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
