"""model_probe（连同 hugging_face/config、pypath、pyvalue、formats 的 P11 修正）的常驻变异检验。

每条变异是一处「应被 test_model_probe.ae 发现」的改错。判据比「fail > 0」更严，按断言标签的
**段**判定。段的取法（``section()``）：

* ``registry`` / ``path[i]`` / ``suffix[i]`` —— 标签里第一个 ``[`` 之前的部分；
* ``probe[名].键`` / ``tree[名].键`` —— ``probe.<组>`` / ``tree.<组>``，组是用例名第一个 ``_`` 之前
  的前缀（gg / gd / cfg / arch / mt / qwen2 / fam / norm / man / tok / ct / q / ds / missing / plain）。

* ``must``：这些段**每一段**都至少要红一条——少了说明该语义没有被断言覆盖；
* ``may`` ：红的段必须全部落在这里——多了说明测试有隐藏耦合（改 A 却在 B 处红）。

两组集合都由「哪一组用例的输入会走到被改的分支」推出，写在每条变异旁边，**不来自实测**
（先跑再抄就成了同义反复）。推导用到的输入事实（哪些用例的配置里有 quantization_config、
哪个用例开了滑窗……）都可以在 oracle_model_probe.py 的夹具定义里逐条核对。

其中 6 条把 P11 修掉的缺陷原样放回去，钉住修正不再回退：
model_probe / config / formats 三处 ``os.read_file``（悄悄去 BOM、不校验 UTF-8）→ ``os.read_text``；
model_probe / formats 两处「UnicodeDecodeError 不该被吞」；pyvalue 的 repr 走 ``str.pyrepr()``。

会写源文件，所以按 PORTING_STATUS §二 P8 坑位第 3 条的要求自带三件套：

1. **落盘备份**：变异前把每个目标写成 ``<目标>.orig``；启动时若发现残留备份（上次被强杀），
   先用备份还原再继续。``aether/`` 不在 git 里，没有版本控制可回滚。
2. **哨兵**：开跑前核对每条变异的每个锚点在目标里**恰好出现一次**，否则一个文件都不动就退出。
3. **sha256**：每次还原后比对；不一致立即中止并保留备份。SIGTERM 转 ``SystemExit``，让
   ``finally`` 有机会执行。

用法::

    python3 mutation_check_model_probe.py      # 退出码 = 判定不通过的变异数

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
TEST = HERE / "test_model_probe.ae"
TARGETS = {
    "model_probe.ae": HERE / "model_probe.ae",
    "hugging_face/config.ae": HERE / "hugging_face" / "config.ae",
    "pyvalue.ae": HERE / "pyvalue.ae",
    "pypath.ae": HERE / "pypath.ae",
    "quantization/formats.ae": HERE / "quantization" / "formats.ae",
}
# 与 run_tests.sh 同一套：环境变量优先，缺省落到 ~/aether（Windows 上用 AETHER_BIN 指向 aether.exe）。
AETHER = os.environ.get("AETHER_BIN") or os.path.expanduser("~/aether/bin/aether")
ENV_LIB = os.environ.get("AETHER_LIB") or os.path.expanduser("~/aether/assets/lib")

UTF = {"probe.cfg", "probe.man", "probe.tok"}      # model_probe._read_json 读的三个文件各有 BOM / 坏 UTF-8 用例
ARCH = {"probe.arch", "tree.arch"}
DS = {"probe.ds", "tree.ds"}


# (名字, 目标文件, [(锚点, 替换), ...], must, may, 说明)
MUTATIONS = [
    # ---------------------------------------------------------------- model_probe.ae
    ("mp_read_json_strips_bom", "model_probe.ae",
     [('        text = os.read_text(path, "utf-8")\n    except IOError:\n        return empty',
       '        text = os.read_file(path)\n    except IOError:\n        return empty')],
     UTF, UTF,
     "P11 修正放回去：read_file 去 BOM、不校验 UTF-8（cfg_bom / tok_cfg_bom / man_bom 被解析，"
     "cfg_bad_utf8 / tok_cfg_bad_utf8 / man_w4a16_bad_utf8 不再抛 UnicodeDecodeError；man_bad_utf8 不红——"
     "formats 会再读一遍 manifest 抛同一条错）"),
    # manifest.json 不在这一条的 must / may 里：formats.detect_source_format 用同一个严格编解码器**再读一遍**
    # manifest.json（formats.py:95），model_probe 这一层吞掉解码错误后 manifest 变成 {}、走到 formats、抛出
    # 同一条 UnicodeDecodeError——对 manifest 是等价变异，任何输入都观察不到。（第一次跑时 must 里写了
    # probe.man，实测不红，追查出的就是这条漏掉的事实；上一条变异则补了 man_bom / man_w4a16_bad_utf8 两个
    # 能分辨读者的用例，而不是把声明改成实测值。）
    ("mp_read_json_swallows_decode", "model_probe.ae",
     [("    except IOError:\n        return empty\n    value: any = null",
       "    except Exception:\n        return empty\n    value: any = null")],
     {"probe.cfg", "probe.tok"}, {"probe.cfg", "probe.tok"},
     "UnicodeDecodeError 被吞成 {}：原版 except (OSError, JSONDecodeError) 接不住它（cfg_bad_utf8 / tok_cfg_bad_utf8）"),
    ("mp_glob_case_insensitive", "model_probe.ae",
     [('            if n.endswith(".gguf"):', '            if n.lower().endswith(".gguf"):')],
     {"probe.gd"}, {"probe.gd"},
     "目录扫描不分大小写：gd_upper（A.GGUF）被当成 GGUF；glob 是大小写敏感的"),
    ("mp_glob_first_of_many", "model_probe.ae",
     [("        if len(names) == 1:", "        if len(names) >= 1:")],
     {"probe.gd"}, {"probe.gd"},
     "两个 .gguf 也取第一个：gd_two"),
    ("mp_glob_skips_dirs", "model_probe.ae",
     [('            if n.endswith(".gguf"):', '            if n.endswith(".gguf") and os.is_file(pypath.join(path, n)):')],
     {"probe.gd"}, {"probe.gd"},
     "glob 只认文件：gd_subdir（名为 sub.gguf 的目录）在原版里算候选"),
    ("mp_file_suffix_endswith", "model_probe.ae",
     [('    if os.is_file(path) and pypath.suffix(path).lower() == ".gguf":',
       '    if os.is_file(path) and path.lower().endswith(".gguf"):')],
     {"probe.gg"}, {"probe.gg"},
     "单文件判定用 endswith 而不是 Path.suffix：gg_dotname（文件名就是 .gguf，suffix 为空）"),
    ("mp_manifest_exact", "model_probe.ae",
     [('    if manifest_format.startswith("deepinfer_w4a16"):', '    if manifest_format == "deepinfer_w4a16":')],
     {"probe.man"}, {"probe.man"},
     "manifest 格式要求全等：man_v1（deepinfer_w4a16_v1）"),
    ("mp_chat_template_not_null", "model_probe.ae",
     [('    report["has_chat_template"] = pyvalue.truthy(chat_template)',
       '    report["has_chat_template"] = chat_template != null')],
     {"probe.ct"}, {"probe.ct"},
     "bool(x) 写成 x is not None：ct_empty / ct_list0 / ct_dict0 / ct_zero / ct_false / ct_fzero"),
    ("mp_reason_always_overwritten", "model_probe.ae",
     [('        if not pyvalue.truthy(_get_or(report, "conversion_required", null)):', "        if true:")],
     {"probe.q"}, {"probe.q"},
     "量化 checkpoint 的 reason 被通用文案覆盖：只有 q_gptq / q_awq / q_alias / q_quantize_config / q_st_only"
     " 同时 conversion_required 且加载成功"),
    ("mp_sliding_window_const", "model_probe.ae",
     [('        use_sliding_window = pyvalue.truthy(_attr(gpt, "use_sliding_window"))',
       "        use_sliding_window = false")],
     {"probe.qwen2"}, {"probe.qwen2"},
     "滑窗开关写死为 false：只有 qwen2_swa 开了滑窗"),
    ("mp_quantization_dropped", "model_probe.ae",
     [('    report["quantization"] = _get_or(config, "quantization_config", null)',
       '    report["quantization"] = null')],
     {"probe.q", "probe.ds"}, {"probe.q", "probe.ds"},
     "丢掉 config 里的 quantization_config：探测失败落到 hf_dense 的 q_unknown / q_bits3 / q_group0，"
     "以及配置里带 fp8 量化段的 ds_*（ds_no_quant 除外）"),
    # ---------------------------------------------------------------- hugging_face/config.ae
    ("cfg_read_file_back", "hugging_face/config.ae",
     [('    hf = json.loads(os.read_text(hf_path, "utf-8")) as dict[str, any]',
       "    hf = json.loads(os.read_file(hf_path)) as dict[str, any]")],
     {"tree.cfg"}, {"tree.cfg"},
     "P11 修正放回去：load_hf_model_config 不校验 UTF-8（只有直调的 tree[cfg_bad_utf8] 走得到——"
     "probe 侧的坏配置在 _read_json 就已经抛了）"),
    ("cfg_arch_len_lt1", "hugging_face/config.ae",
     [("    if items == null or len(items) != 1 or not (items[0] is str):",
       "    if items == null or len(items) < 1 or not (items[0] is str):")],
     ARCH, ARCH,
     "architectures 多于一个也放行：arch_two / arch_two_ctrl（probe 与 tree 两侧）"),
    ("cfg_registry_unchecked", "hugging_face/config.ae",
     [("    if not SUPPORTED_ARCHITECTURES.contains(architecture):", "    if false:")],
     ARCH, ARCH,
     "不查注册表：arch_unknown / arch_quote / arch_ctrl / arch_unicode 落进 model_spec，报错文案变了"),
    ("cfg_family_drops_gemma2", "hugging_face/config.ae",
     [('_SPEC_FAMILIES: list[any] = ["qwen2", "llama", "mistral", "gemma", "gemma2"]',
       '_SPEC_FAMILIES: list[any] = ["qwen2", "llama", "mistral", "gemma"]')],
     {"probe.fam", "tree.fam"}, {"probe.fam", "tree.fam"},
     "qwen2 族分派漏了 gemma2：fam_gemma2"),
    ("cfg_source_map_strict", "hugging_face/config.ae",
     [("            if s <= layer and s > best:", "            if s < layer and s > best:")],
     {"tree.ds"}, {"tree.ds"},
     "「不晚于本层的最近源层」写成「早于本层」：源层自己映射到前一个源层（只有树里看得见，"
     "probe 侧的 V4.1 结果都止于 model_type 的 AttributeError）"),
    ("cfg_prefill_no_stopiteration", "hugging_face/config.ae",
     [('    raise StopIteration("")', "    return len(ratios)")],
     DS, DS,
     "next() 没有 ratio==1 时不抛 StopIteration：ds_no_prefill_layer（probe 与 tree 两侧）"),
    ("cfg_attn_no_lm_head_slot", "hugging_face/config.ae",
     [("    specs.append(null)\n", "")],
     {"tree.ds"}, {"tree.ds"},
     "attn_module_list 少了 lm head 的 None 占位（只有树里看得见）"),
    # ---------------------------------------------------------------- pyvalue.ae
    ("pv_eq_strict_types", "pyvalue.ae",
     [("    if _is_num(a) and _is_num(b):", "    if _is_num(a) and _is_num(b) and type_name_py(a) == type_name_py(b):")],
     DS, DS,
     "Python == 不再跨 bool / int / float：ds_py_equality（0 == False、1.0 == 1、[32.0, 32] == [32, 32]）"),
    ("pv_first_char_whole_str", "pyvalue.ae",
     [("    if value is str:\n        return str(value[0])\n", "    if value is str:\n        return value\n")],
     {"probe.arch"}, {"probe.arch"},
     "(x or [\"\"])[0] 对字符串取整串而不是首字符：arch_str / arch_cjk（只在 probe 侧取值）"),
    ("pv_dict_no_keyerror", "pyvalue.ae",
     [('        raise KeyError("0")', '        return ""')],
     {"probe.arch"}, {"probe.arch"},
     "非空 dict 按键 0 取不再 KeyError：arch_dict"),
    ("pv_float_zero_truthy", "pyvalue.ae",
     [("        return value != 0.0", "        return true")],
     {"probe.ct"}, {"probe.ct"},
     "bool(0.0) 为真：ct_fzero（JSON 值里唯一走到 truthy(float) 的用例）"),
    ("pv_repr_naive", "pyvalue.ae",
     [("    return value.pyrepr()", "    return \"'\" + value + \"'\"")],
     ARCH, ARCH,
     "P11 修正放回去（更粗的版本）：repr 不选引号、不转义——arch_quote / arch_ctrl / arch_unicode / "
     "arch_two_ctrl 的报错文案（probe 与 tree 两侧）"),
    # ---------------------------------------------------------------- pypath.ae
    ("pp_triple_slash_kept", "pypath.ae",
     [("        if n == 2:", "        if n >= 2:")],
     {"path"}, {"path"},
     "开头三个以上的 / 也保留成 //：///a/b（probe 的输入都以单个 / 开头）"),
    ("pp_suffix_leading_dot", "pypath.ae",
     [("    if 0 < i and i < len(n) - 1:", "    if 0 <= i and i < len(n) - 1:")],
     {"suffix", "probe.gg", "parts"}, {"suffix", "probe.gg", "parts"},
     "名字以点开头也算后缀：suffix('.gguf') 与 gg_dotname；P13 起 parts 段的 stem('.gguf') 也走 suffix"),
    ("pp_dot_segment_kept", "pypath.ae",
     [('        if part == "" or part == ".":', '        if part == "":')],
     {"path", "probe.norm", "join"}, {"path", "probe.norm", "join"},
     "不去掉 . 段：/a/./b、./x 与 norm_dot / norm_dot_tail 的报告 path；P13 的 join 段里 ('.', 'x') 与 "
     "('/a/./b', './c')（parts 段的输入只有单独的 '.'，规范化结果与原来相同，不红）"),
    ("pp_join_double_slash", "pypath.ae",
     [('    if name.startswith("/") or base == "":\n        return normalize(name)\n    if base.endswith("/"):\n'
       '        return normalize(base + name)\n    return normalize(base + "/" + name)\n',
       '    return normalize(base + "/" + name)\n')],
     {"join"}, {"join"},
     "P13 修正放回去：join 一律补 /——Path('/') / '.cache' 变成 //.cache、绝对的 name 不再取代 base、空 base 变成 /x"
     "（model_probe / config 的 join 都是「绝对根 + 相对名」，不受影响）"),
    ("pp_name_dot", "pypath.ae",
     [('    if s == "/" or s == "//" or s == ".":      # "." 没有名字（P13 修正：Path(".").name == ""）\n',
       '    if s == "/" or s == "//":\n')],
     {"parts"}, {"parts"},
     "P13 修正放回去：Path('.').name 给 '.'（suffix('.') 的结果不变，只有 parts 段的 name / stem 看得见）"),
    # ---------------------------------------------------------------- quantization/formats.ae
    ("fmt_read_json_strips_bom", "quantization/formats.ae",
     [('        text = os.read_text(path, "utf-8")\n    except IOError:\n        return {}',
       "        text = os.read_file(path)\n    except IOError:\n        return {}")],
     {"probe.q"}, {"probe.q"},
     "P11 修正放回去：formats._read_json 去 BOM、不校验 UTF-8——q_qc_bom 被认成 GPTQ、q_qc_bad_utf8 不抛"),
    ("fmt_value_error_swallows_decode", "quantization/formats.ae",
     [('        text = os.read_text(path, "utf-8")\n    except IOError:\n        return {}',
       '        text = os.read_text(path, "utf-8")\n    except ValueError:\n        return {}\n    except IOError:\n        return {}')],
     {"probe.q"}, {"probe.q"},
     "P11 修正放回去：except ValueError 把 UnicodeDecodeError（ValueError 子类）一起吞了——q_qc_bad_utf8"),
]

FAIL_RE = re.compile(r"^FAIL (\S+)$", re.MULTILINE)
COUNT_RE = re.compile(r"^---- pass=(\d+) fail=(\d+)$", re.MULTILINE)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def section(label: str) -> str:
    head = label.split("[", 1)[0]
    if head in ("probe", "tree"):
        name = label[len(head) + 1:].split("]", 1)[0]
        return head + "." + name.split("_", 1)[0]
    return head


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
        print(f"[{mid}] pass={mp} fail={mf} 段={dict(sorted(counts.items()))} -> {verdict}", flush=True)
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
    print(f"\n{len(TARGETS)} 个目标文件均已还原（sha256 与改前一致），落盘备份已删除。")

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
        print(f"  {mid:32s} {verdict:7s} fail={total:<4d} must={','.join(sorted(must))}")
    print(f"\n通过 {len(results) - bad} / {len(results)}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
