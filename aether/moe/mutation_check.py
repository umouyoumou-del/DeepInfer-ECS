"""变异测试驱动（P3 / Task #5 的硬判据核验）。

判据（HANDOFF_P3.md §8）：
    故意注入 N 个变异，跑测试后**「失败标签集合」必须与预先声明的集合完全相等**。
    多失败一条 → 测试有隐藏耦合；少失败一条 → 该处没有覆盖。两种都算不通过。

用法::

    python moe/mutation_check.py

设计要点
--------
1. **声明集合不来自实测**：每条声明的失败标签都由 ``expected_gguf_index.json``
   独立推导（本文件里的 declare_* 函数），与被测实现无关。若从实测反推，
   这项检验就退化成同义反复。
2. **只改必要跨度**：每个变异用「唯一锚点字符串替换」注入，替换时用等长以外的
   改动都在锚点内完成，避免整块重写导致额外语义变化。
3. **自动兜底**：实现文件先备份到内存，``finally`` 里无条件写回；即使测试
   中途崩溃、Ctrl-C 或超时，``gguf_index.ae`` 也一定回到原样。
4. **判定按集合比较**：实测失败集合（去掉重复，因为一个标签只可能失败一次）
   与声明集合做对称差，两侧都为空才算通过。
"""

import hashlib
import json
import os
import re
import signal
import struct
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMPL = os.path.join(HERE, "gguf_index.ae")
TEST = os.path.join(HERE, "test_gguf_index.ae")
BASELINE = os.path.join(HERE, "expected_gguf_index.json")
FIXTURES = os.path.join(HERE, "_fixtures_gguf_index")
# 变异期间的落盘备份：只有一次运行在变异体还没还原时被强杀，它才会残留。
BACKUP = IMPL + ".orig"
# 与 run_tests.sh 同一套：环境变量优先，缺省落到 ~/aether（Windows 上用 AETHER_BIN 指向 aether.exe）。
AETHER = os.environ.get("AETHER_BIN") or os.path.expanduser("~/aether/bin/aether")
AETHER_LIB = os.environ.get("AETHER_LIB") or os.path.expanduser("~/aether/assets/lib")


# ----------------------------------------------------------------- 变异定义 --
# (id, 说明, 锚点(原文), 替换文本, 声明失败集合的推导函数名)
MUTATIONS = []


def mutation(mut_id, note, anchor_key):
    """把 declare_* 函数登记成一条变异（anchor_key 指向 ANCHORS 里的注入点）。"""
    def wrap(declare_fn):
        MUTATIONS.append((mut_id, note, anchor_key, declare_fn))
        return declare_fn
    return wrap


@mutation("M1", "byte_shape 末维少乘 block_size（改为 // type_size）", "bs_last_block")
def declare_m1(expected):
    """只有 block_size != 1 的**量化**张量才会被这个变异改变。

    block_size == 1 时 ``// 1 * type_size`` 与 ``// 1 // type_size * type_size``
    数值关系不唯一，故只声明 block_size != 1 的量化条目；实测若多出
    block_size == 1 的条目，说明变异覆盖面与推导不符，按判据算不通过。
    """
    out = []
    for tag, case in expected["tensors"].items():
        for name, t in case["tensors"].items():
            if t["is_quantized"] and t["block_size"] != 1:
                out.append("%s.t[%s].byte_shape" % (tag, name))
    for fmt, cases in expected["dequant"].items():
        for i, c in enumerate(cases):
            if c["is_quantized"] and c["block_size"] != 1:
                out.append("%s[%d].byte_shape" % (fmt, i))
    return sorted(out)


@mutation("M2", "删掉 alignment 的 2 的幂次校验（保留 <1 校验）", "align_pow2")
def declare_m2(expected):
    """align_3 / align_6 / align_100 会从 GGUFError 变成正常打开。

    align_0 仍被 ``< 1`` 拦住，故不受影响 —— 这一条同时验证「校验被**部分**
    删除」也能被抓住。夹具 header_end=98（mod32=2，data_start=128），三种
    非法对齐打开后 data_start 仍是 128、张量名仍是 ``['w']``，与基准的
    error 记录不同，故失败。
    """
    e = expected["errors"]
    out = []
    for tag in ("bad_align_3", "bad_align_6", "bad_align_100"):
        if "error" in e[tag]:          # 只要基准里它确实是报错的
            out.append(tag)
    return sorted(out)


@mutation("M3", "rank 上界从 8 放宽到 16", "rank_max")
def declare_m3(expected):
    """秩 9 的夹具会通过校验；秩 0 仍被 ``< 1`` 拦住。

    rank_9.gguf 的原始字节里 n_dims=9 但只写了 9 个 dim 就结束，放宽后
    会撞上后续读取越界，报的是**别种**错误，往后再拼不出 ``OK:version|...``，
    因此与基准的 ``invalid rank 9`` 不符 → 失败。
    """
    e = expected["errors"]
    return ["bad_rank_9"] if "error" in e["bad_rank_9"] else []


@mutation("M4", "报错文案 invalid → refused（对齐校验）", "align_msg")
def declare_m4(expected):
    """四条 align 夹具都会报同一条被改写的文案。"""
    e = expected["errors"]
    out = []
    for tag in ("bad_align_0", "bad_align_3", "bad_align_6", "bad_align_100"):
        msg = e[tag].get("message", "")
        if "invalid GGUF alignment" in msg:
            out.append(tag)
    return sorted(out)


@mutation("M5", "data_start 用 floor 对齐而非 ceil", "align_floor")
def declare_m5(expected):
    """影响面必须按**夹具字节**算，不能只看 ``data_start`` 那一条断言。

    floor 对齐把 ``data_start`` 减小 ``header_end % alignment`` 字节，于是
    ``data_start + offset`` 这个绝对起点整体左移，**所有按字节读出来的断言
    都跟着变**：raw_whole_u8 / raw_head_u8 / raw_tail_u8 / raw_u8 /
    read_tensor / dequantize_direct。只声明 ``.data_start`` 是漏的。

    所以这里独立解析每份夹具的头部（不依赖被测实现，也不依赖本测试），
    得到 header_end，然后对每个张量把「真实 data_start 起的字节」与
    「floor 后 data_start 起的字节」逐段比较：不一致的断言才算受影响。

    三处例外要单独处理：

    * **BF16 的 read_tensor**：基准本身就是 ``NotImplementedError``（BF16 走
      非量化分支直接拒），与字节无关，故不受影响、不声明。
    * **ok_mmap / ok_nommap**：成功时拼的是 ``version|data_start|names``，
      data_start 一变这条断言就失败。
    * **truncated_1 / 16 / 64**：文案里带 ``required_size = data_start +
      tensor_data_bytes``，data_start 一变数字就变，故必失败；
      ``truncated_4096`` 是头部本身读不全，够不到 data_start，不受影响。
    """
    parsed = {}
    for name in sorted(os.listdir(FIXTURES)):
        if name.endswith(".gguf"):
            parsed[name] = _parse_header(os.path.join(FIXTURES, name))

    def data_starts(path_name):
        """(真实 data_start, floor 后的 data_start)；解析失败给 None。"""
        info = parsed.get(path_name)
        if info is None:
            return None
        header_end = info[0]
        align = 32                       # 全部夹具的 general.alignment 都是 32
        return ((header_end + align - 1) // align * align,
                header_end // align * align)

    def shifted(path_name, offset, nbytes):
        """真实起点与 floor 起点读出来的字节段不同 → 该处断言会失败。"""
        rng = data_starts(path_name)
        info = parsed.get(path_name)
        if rng is None or info is None:
            return True                  # 解析不了就保守声明
        real, mut = rng
        blob = info[2]
        a = blob[real + offset: real + offset + nbytes]
        b = blob[mut + offset: mut + offset + nbytes]
        return a != b

    out = []

    # ---- tensors 段 ----
    for tag, case in expected["tensors"].items():
        path_name = tag + ".gguf"
        rng = data_starts(path_name)
        if rng is not None and rng[0] != rng[1]:
            out.append(tag + ".data_start")
        for name in case["tensors"]:
            nb = case["tensors"][name]["nbytes"]
            label = "%s.t[%s]" % (tag, name)
            if shifted(path_name, 0, nb):
                out.append(label + ".raw_whole_u8")
                out.append(label + ".raw_head_u8")
            tail_at = nb - 4 if nb - 4 >= 0 else 0
            if shifted(path_name, tail_at, 4):
                out.append(label + ".raw_tail_u8")

    # ---- dequant 段 ----
    for fmt, cases in expected["dequant"].items():
        for pos, c in enumerate(cases):
            path_name = "dq_%s_%d.gguf" % (fmt, c["seed"])
            label = "%s[%d]" % (fmt, pos)
            if not shifted(path_name, 0, c["nbytes"]):
                continue
            out.append(label + ".raw_u8")
            out.append(label + ".dequantize_direct")
            # 基准里 read_tensor 已经报错（BF16），它不碰字节，保持不变
            if "error" not in c["read_tensor"]:
                out.append(label + ".read_tensor")

    # ---- errors 段 ----
    e = expected["errors"]
    for tag in ("ok_mmap", "ok_nommap"):
        if tag in e and "error" not in e[tag]:
            out.append(tag)
    # inspect_gguf 的成功结果把 data_start 直接当数字报出来（inspect.gguf 的
    # header_end=131 → 真实 160、floor 128），数字一变这条断言就失败。
    # 注意它在 ``ok`` 层，不在顶层。
    ins = e.get("inspect_gguf", {})
    if isinstance(ins, dict) and "data_start" in ins.get("ok", {}):
        rng = data_starts("inspect.gguf")
        if rng is not None and rng[0] != rng[1]:
            out.append("inspect.data_start")
    # 文案含 required_size = data_start + tensor_data_bytes 的三条
    for tag in ("truncated_1", "truncated_16", "truncated_64"):
        if tag in e:
            out.append(tag)

    return sorted(set(out))


# 夹具目录名：基准里凡是渲染了夹具路径的字符串都含它（KeyError 里是 "//_fixtures_gguf_index//"）。
FIX_MARK = "_fixtures_gguf_index"


def _strings(value):
    """递归列出 JSON 里的全部字符串。"""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def declare_path_echo(expected):
    """凡是基准里渲染了夹具路径的断言，都会因为回显的路径变了而失败。

    按测试读基准的位置逐处映射成断言标签（与 test_gguf_index.ae 的标签一一对应）：

      tensors.<tag>.path                     → <tag>.path
      errors.<tag>.message（顶层简单错误）   → <tag>
      errors.read_raw_bounds.ok.<k>.message  → read_raw_bounds[<k>]
      errors.expert_paths.ok.<k>.message     → expert_paths[<k>]
      errors.inspect_gguf.ok.path            → inspect.path

    最后与「整份基准里含夹具路径的字符串总数」对账：映射若漏了哪一处就直接报错，
    而不是悄悄少声明一条。
    """
    out = []
    for tag, case in expected["tensors"].items():
        if FIX_MARK in case.get("path", ""):
            out.append(tag + ".path")
    e = expected["errors"]
    for tag, rec in e.items():
        if isinstance(rec, dict) and FIX_MARK in rec.get("message", ""):
            out.append(tag)
    for group in ("read_raw_bounds", "expert_paths"):
        for key, rec in e.get(group, {}).get("ok", {}).items():
            if isinstance(rec, dict) and FIX_MARK in rec.get("message", ""):
                out.append("%s[%s]" % (group, key))
    if FIX_MARK in e.get("inspect_gguf", {}).get("ok", {}).get("path", ""):
        out.append("inspect.path")
    total = sum(1 for s in _strings(expected) if FIX_MARK in s)
    if total != len(out):
        raise RuntimeError(
            "基准里有 %d 处夹具路径，只映射出 %d 条断言标签：declare_path_echo 需要同步"
            % (total, len(out)))
    return sorted(out)


@mutation("M6", "GGUFIndex 入口把路径分隔符写重（a/b → a//b）", "path_double_sep")
def declare_m6(expected):
    """POSIX 与 Windows 都把连续分隔符当成一个：文件照常打开、解析结果不变，唯一的
    可观测差异是回显出来的路径。比对口径若把 "//" 折叠成 "/"，这条变异就看不见
    （P9 改比较口径时专门为此加的护栏，见 test_gguf_index.ae「路径口径」）。
    """
    return declare_path_echo(expected)


@mutation("M7", "GGUFIndex 入口把路径改成相对 cwd 的相对路径", "path_relative")
def declare_m7(expected):
    """本脚本从 aether/ 根目录启动测试，相对路径照样打得开，唯一的可观测差异是回显
    出来的路径少了根。比对口径若只比「aether/ 之后的部分」，这条变异就看不见。
    """
    return declare_path_echo(expected)


# ------------------------------------------------------------------ 夹具解析 --
# 独立解析 GGUF 头部，**不复用被测实现**——否则推导声明集合时就把实现的口径
# 当成事实，检验会退化成同义反复。
_FIXED_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                10: 8, 11: 8, 12: 8}


def _parse_header(path):
    """返回 (header_end, [(name, dims, qtype, offset), ...], 原始字节)；坏文件给 None。"""
    with open(path, "rb") as fh:
        blob = fh.read()
    if len(blob) < 4 or blob[:4] != b"GGUF":
        return None
    try:
        p = 4
        p += 4                                    # version
        tensor_count = struct.unpack_from("<Q", blob, p)[0]
        p += 8
        meta_count = struct.unpack_from("<Q", blob, p)[0]
        p += 8
        for _ in range(meta_count):
            klen = struct.unpack_from("<Q", blob, p)[0]
            p += 8 + klen
            vtype = struct.unpack_from("<I", blob, p)[0]
            p += 4
            if vtype == 8:                        # str
                slen = struct.unpack_from("<Q", blob, p)[0]
                p += 8 + slen
            elif vtype == 9:                      # array
                etype = struct.unpack_from("<I", blob, p)[0]
                p += 4
                cnt = struct.unpack_from("<Q", blob, p)[0]
                p += 8
                for _j in range(cnt):
                    if etype == 8:
                        slen = struct.unpack_from("<Q", blob, p)[0]
                        p += 8 + slen
                    else:
                        p += _FIXED_WIDTH[etype]
            else:
                p += _FIXED_WIDTH[vtype]
        tensors = []
        for _ in range(tensor_count):
            nlen = struct.unpack_from("<Q", blob, p)[0]
            p += 8
            name = blob[p:p + nlen].decode("utf-8", "replace")
            p += nlen
            ndim = struct.unpack_from("<I", blob, p)[0]
            p += 4
            dims = [struct.unpack_from("<Q", blob, p + 8 * i)[0] for i in range(ndim)]
            p += 8 * ndim
            qtype = struct.unpack_from("<I", blob, p)[0]
            p += 4
            offset = struct.unpack_from("<Q", blob, p)[0]
            p += 8
            tensors.append((name, dims, qtype, offset))
    except (struct.error, KeyError):
        return None
    return p, tensors, blob


# ------------------------------------------------------------------ 实现替换 --
# 锚点 -> (原文片段, 变异片段)。锚点在实现文件里必须唯一出现。
ANCHORS = {
    "bs_last_block": (
        "last = rev[rev.length - 1] // self.block_size * self.type_size",
        "last = rev[rev.length - 1] // self.type_size",
    ),
    "align_pow2": (
        "if self.alignment < 1 or (self.alignment & (self.alignment - 1)) != 0:",
        "if self.alignment < 1:",
    ),
    "rank_max": (
        "if n_dims < 1 or n_dims > 8:",
        "if n_dims < 1 or n_dims > 16:",
    ),
    "align_msg": (
        'raise gguf_error.GGUFError("invalid GGUF alignment " + str(self.alignment))',
        'raise gguf_error.GGUFError("refused GGUF alignment " + str(self.alignment))',
    ),
    "align_floor": (
        "(header_end + self.alignment - 1) // self.alignment * self.alignment",
        "header_end // self.alignment * self.alignment",
    ),
    # M6 / M7 都在 GGUFIndex.__init__ 入口改写形参 path，于是 self.path、FileNotFoundError、
    # GGUFError、KeyError 里回显的路径一起变（_Reader.__init__ 也有一行 self.path = path，
    # 所以锚点带上 def 行才唯一）。
    "path_double_sep": (
        "    def __init__(self, path: str, use_mmap: bool = true):\n"
        "        self.path = path\n",
        "    def __init__(self, path: str, use_mmap: bool = true):\n"
        "        path = path.replace(os.path.sep, os.path.sep + os.path.sep)\n"
        "        self.path = path\n",
    ),
    "path_relative": (
        "    def __init__(self, path: str, use_mmap: bool = true):\n"
        "        self.path = path\n",
        "    def __init__(self, path: str, use_mmap: bool = true):\n"
        "        path = os.path.relpath(path)\n"
        "        self.path = path\n",
    ),
}


# ------------------------------------------------------------------ 运行测试 --
FAIL_RE = re.compile(r"^FAIL (\S+)$", re.MULTILINE)
COUNT_RE = re.compile(r"^---- pass=(\d+) fail=(\d+)$", re.MULTILINE)


def run_test():
    """跑一次 test_gguf_index.ae，返回 (失败标签列表, pass, fail)。"""
    env = dict(os.environ)
    env["AETHER_LIB"] = AETHER_LIB
    proc = subprocess.run(
        [AETHER, "run", os.path.join("moe", "test_gguf_index.ae")],
        cwd=ROOT, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    fails = FAIL_RE.findall(out)
    m = COUNT_RE.search(out)
    if m is None:
        raise RuntimeError("测试没有打印计数行，输出尾部：\n" + out[-2000:])
    return fails, int(m.group(1)), int(m.group(2))


def apply_mutation(anchor_key):
    """把原始实现写成变异版，返回原文（供回滚）。"""
    with open(IMPL, "r", encoding="utf-8", newline="") as fh:
        original = fh.read()
    old, new = ANCHORS[anchor_key]
    hits = original.count(old)
    if hits != 1:
        raise RuntimeError(
            "锚点 %r 在实现里出现 %d 次（应为 1 次），变异无法唯一定位"
            % (anchor_key, hits)
        )
    with open(IMPL, "w", encoding="utf-8", newline="") as fh:
        fh.write(original.replace(old, new, 1))
    return original


def restore(original):
    with open(IMPL, "w", encoding="utf-8", newline="") as fh:
        fh.write(original)


def sha256_of(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ---------------------------------------------------------------------- main --
def main():
    # SIGTERM 默认直接结束进程、finally 不执行；转成 SystemExit 让还原逻辑有机会跑。
    # SIGKILL / 断电拦不住，所以变异期间另有落盘备份 BACKUP 兜底（aether/ 不在 git
    # 里，没有版本控制可回滚）。
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))

    with open(BASELINE, "r", encoding="utf-8") as fh:
        expected = json.load(fh)

    print("=" * 78)
    print("变异测试（判据：失败标签集合 == 预先声明集合，双向相等）")
    print("=" * 78)

    if os.path.exists(BACKUP):
        # 上一次运行在变异期间被强杀：实现文件可能还停在变异体上，备份才是原文。
        shutil.copyfile(BACKUP, IMPL)
        print("\n!! 发现上次运行残留的备份 %s，已用它还原 gguf_index.ae 后再继续。" % BACKUP)

    # 声明集合全部先算好：推导若出错（如 declare_path_echo 对账不平），一个文件都还没动。
    declared_sets = {}
    for mut_id, _note, _anchor_key, declare in MUTATIONS:
        declared_sets[mut_id] = sorted(set(declare(expected)))

    # 先跑一次干净基线，必须全绿；否则后面的差异没有意义
    with open(IMPL, "r", encoding="utf-8", newline="") as fh:
        pristine = fh.read()
    pristine_sha = sha256_of(IMPL)
    # 哨兵：每个锚点在原文里必须恰好出现一次。先全部核对，再动文件。
    for key, (old, _new) in ANCHORS.items():
        hits = pristine.count(old)
        if hits != 1:
            print("!! 锚点 %r 在实现里出现 %d 次（应为 1 次），脚本需与实现同步，中止。"
                  % (key, hits))
            return 5
    base_fails, base_pass, base_fail = run_test()
    print("\n[基线] pass=%d fail=%d" % (base_pass, base_fail))
    if base_fail != 0 or base_fails:
        print("  !! 基线不是全绿，变异测试不具备判定力，中止。")
        for tag in base_fails[:20]:
            print("     FAIL", tag)
        return 2
    print("  基线全绿，判定力成立。")

    with open(BACKUP, "w", encoding="utf-8", newline="") as fh:
        fh.write(pristine)

    summary = []
    for mut_id, note, anchor_key, _declare in MUTATIONS:
        declared = declared_sets[mut_id]
        print("\n" + "-" * 78)
        print("[%s] %s" % (mut_id, note))
        print("  预设失败标签 %d 条" % len(declared))

        original = apply_mutation(anchor_key)
        try:
            got_fails, got_pass, got_fail = run_test()
        finally:
            restore(original)
        if sha256_of(IMPL) != pristine_sha:
            print("!! [%s] 还原后 sha256 与原文不符；原文备份保留在 %s，中止。" % (mut_id, BACKUP))
            return 3

        got = sorted(set(got_fails))
        missing = sorted(set(declared) - set(got))   # 少失败 → 漏覆盖
        extra = sorted(set(got) - set(declared))     # 多失败 → 隐藏耦合

        print("  实测 pass=%d fail=%d（去重后 %d 条）" % (got_pass, got_fail, len(got)))
        ok = not missing and not extra
        if missing:
            print("  ✗ 少失败 %d 条（该处没有被断言覆盖）：" % len(missing))
            for tag in missing[:15]:
                print("      ", tag)
            if len(missing) > 15:
                print("       ... 另有 %d 条" % (len(missing) - 15))
        if extra:
            print("  ✗ 多失败 %d 条（测试有隐藏耦合）：" % len(extra))
            for tag in extra[:15]:
                print("      ", tag)
            if len(extra) > 15:
                print("       ... 另有 %d 条" % (len(extra) - 15))
        if ok:
            print("  ✓ 集合完全相等")
        summary.append((mut_id, note, len(declared), len(got), ok, missing, extra))

    # 收尾：确认实现已还原
    with open(IMPL, "r", encoding="utf-8", newline="") as fh:
        restored = fh.read()
    print("\n" + "=" * 78)
    if restored != pristine or sha256_of(IMPL) != pristine_sha:
        print("!! 实现文件未能还原；原文备份保留在 %s" % BACKUP)
        return 3
    os.remove(BACKUP)
    print("实现文件已还原为原始内容（字节级一致，sha256 %s…）。" % pristine_sha[:16])

    # 还原后再跑一次，确认没有残留
    final_fails, final_pass, final_fail = run_test()
    print("[复跑] pass=%d fail=%d" % (final_pass, final_fail))
    if final_fail != 0:
        print("!! 还原后基线不再全绿，请检查还原是否完整。")
        return 4

    bad = [s for s in summary if not s[4]]
    print()
    print("=" * 78)
    print("汇总")
    print("=" * 78)
    print("%-4s %-46s %6s %6s %s" % ("ID", "变异", "声明", "实测", "判定"))
    for mut_id, note, want_n, got_n, ok, _m, _e in summary:
        print("%-4s %-46s %6d %6d %s"
              % (mut_id, note[:46], want_n, got_n, "PASS" if ok else "FAIL"))
    print()
    if bad:
        print("不通过：%d/%d 个变异的失败集合与声明不符。" % (len(bad), len(summary)))
        return 1
    print("全部 %d 个变异通过：失败标签集合与预先声明集合**完全相等**。" % len(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())