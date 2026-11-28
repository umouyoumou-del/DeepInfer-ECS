"""gguf_split 的 oracle：用真实 Python 代码生成 Aether 侧的对拍基准。

三条绕行：

1. ``deepinfer.moe.gguf_index`` 会连带 ``deepinfer/__init__.py`` 的 ``import torch``，
   而且它本身依赖 numpy。这里把 ``deepinfer`` / ``deepinfer.moe`` /
   ``deepinfer.moe.gguf_index`` 三个键都塞进 ``sys.modules`` 当桩包，
   再用 ``exec`` 直接执行 ``gguf_split.py`` 源码——绕开整个包导入链。

2. ``GGUFIndex`` 换成 ``FakeGGUFIndex``：由 ``PARTS`` 表按文件名给出 metadata /
   version / tensors，``tensor()`` 返回 ``"tag:name"`` 形式的字符串，
   这样「转发到了哪个分片」是可观察的。构造时也不读文件，
   所以 ``SplitGGUFIndex`` 的用例只需要名字，不需要真的 GGUF 内容。

3. ``discover_split_shards`` 走真实文件系统：在 ``_fixtures_split`` 下真的建目录、
   真的写空 ``.gguf`` 文件。两侧共用同一套夹具目录，错误消息里的路径因此逐字相同
   （比对前统一把 ``\\`` 换成 ``/``）。

产物 ``expected_gguf_split.json`` 供 ``test_gguf_split.ae`` 逐串比对。
"""

from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # X:/DeepInfer-ECS
SRC = ROOT / "deepinfer" / "moe" / "gguf_split.py"
FIX = HERE / "_fixtures_split"
OUT = HERE / "expected_gguf_split.json"


# ---------------------------------------------------------------- 桩包 + 假索引


class GGUFError(RuntimeError):
    """与 gguf_index.py 同名的同级类。"""


class GGUFTruncatedError(GGUFError):
    """同上。"""


# 每个分片档案：version / metadata / tensors（名字 -> 任意标记）/ closable / tag
PARTS: dict[str, dict] = {}


def part(name, *, version=3, metadata=None, tensors=None, closable=True, tag=None):
    PARTS[name] = {
        "version": version,
        "metadata": dict(metadata or {}),
        "tensors": {t: (tag or name) for t in (tensors or [])},
        "closable": closable,
        "tag": tag or name,
        "closed": False,
    }


class FakeGGUFIndex:
    """按文件名从 PARTS 取数据的假索引；未知名字给一份默认档案。"""

    def __init__(self, path, *, use_mmap=True):
        self.path = Path(path)
        self.use_mmap = use_mmap
        profile = PARTS.get(self.path.name)
        if profile is None:
            profile = {
                "version": 3,
                "metadata": {},
                "tensors": {},
                "closable": False,
                "tag": "default",
                "closed": False,
            }
            PARTS[self.path.name] = profile
        self._profile = profile
        self.metadata = dict(profile["metadata"])
        self.version = profile["version"]
        self.tensors = dict(profile["tensors"])

    def _mark(self, name):
        return f"{self._profile['tag']}:{name}"

    def tensor(self, name):
        if name not in self.tensors:
            raise KeyError(f"GGUF tensor {name!r} was not found in {self.path}")
        return self._mark(name)

    def tensor_names(self, prefix=""):
        return sorted(n for n in self.tensors if n.startswith(prefix))

    def read_tensor(self, name):
        if name not in self.tensors:
            raise KeyError(f"GGUF tensor {name!r} was not found in {self.path}")
        return "read:" + self._mark(name)

    def expert_tensor(self, name, expert_index, **kwargs):
        if name not in self.tensors:
            raise KeyError(f"GGUF tensor {name!r} was not found in {self.path}")
        return f"expert:{expert_index}:" + self._mark(name)


class ClosableFakeGGUFIndex(FakeGGUFIndex):
    def close(self):
        self._profile["closed"] = True


def open_part(path, *, use_mmap=True):
    """工厂：closable 的档案给带 close() 的子类，否则给没有 close() 的版本。"""
    cls = ClosableFakeGGUFIndex if _profile_for(path)["closable"] else FakeGGUFIndex
    return cls(path, use_mmap=use_mmap)


def _profile_for(path):
    name = Path(path).name
    if name not in PARTS:
        PARTS[name] = {
            "version": 3, "metadata": {}, "tensors": {},
            "closable": False, "tag": "default", "closed": False,
        }
    return PARTS[name]


def load_module():
    stub = types.ModuleType("deepinfer.moe.gguf_index")
    # 名字要对齐 `from deepinfer.moe.gguf_index import GGUFError, GGUFIndex`
    stub.GGUFError = GGUFError
    stub.GGUFTruncatedError = GGUFTruncatedError
    stub.GGUFIndex = FakeGGUFIndex
    for pkg_name in ("deepinfer", "deepinfer.moe"):
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = []          # 让它看起来像个包，避免再去找真的 __init__.py
        sys.modules[pkg_name] = pkg
    sys.modules["deepinfer.moe.gguf_index"] = stub

    mod = types.ModuleType("gguf_split")
    mod.__file__ = str(SRC)
    src = SRC.read_text(encoding="utf-8")
    exec(compile(src, str(SRC), "exec"), mod.__dict__)
    return mod


# ---------------------------------------------------------------- 工具


def norm(path) -> str:
    return str(path).replace("\\", "/")


def record(call):
    """执行一个用例，返回「出错了」或「返回值」两种形状。"""
    try:
        return {"ok": call()}
    except BaseException as exc:                       # noqa: BLE001 - 就是要抓全部
        message = exc.args[0] if (isinstance(exc, KeyError) and exc.args) else str(exc)
        return {"error": type(exc).__name__, "message": message}


# ---------------------------------------------------------------- 夹具


DISCOVER_FILES = {
    "d_ok": ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"],
    "d_plain": ["plain.gguf"],
    "d_two": [
        "m-00001-of-00002.gguf", "m-00002-of-00002.gguf",
        "o-00001-of-00002.gguf", "o-00002-of-00002.gguf",
    ],
    "d_gap": ["m-00001-of-00003.gguf", "m-00003-of-00003.gguf"],
    "d_gap_first": ["m-00002-of-00003.gguf", "m-00003-of-00003.gguf"],
    "d_empty": [],
    "d_othertotal": [
        "m-00001-of-00003.gguf", "m-00002-of-00003.gguf",
        "m-00003-of-00003.gguf", "m-00004-of-00004.gguf",
    ],
    "d_greedy": ["a-b-00001-of-00002.gguf", "a-b-00002-of-00002.gguf"],
    "d_nested/n": ["n-00001-of-00002.gguf", "n-00002-of-00002.gguf"],
    "d_single": ["solo-00001-of-00001.gguf"],
    "d_unpadded": ["u-1-of-3.gguf", "u-2-of-3.gguf", "u-3-of-3.gguf"],
    "d_noise": [
        "m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf",
        "notes.txt", "m-00004-of-00003.bin",
    ],
}


def build_fixtures():
    if FIX.exists():
        shutil.rmtree(FIX)
    for rel, names in DISCOVER_FILES.items():
        directory = FIX / rel
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            (directory / name).write_bytes(b"")


# ---------------------------------------------------------------- 用例定义


SHARD_NAMES = [
    "model-00001-of-00003.gguf",
    "a-b-1-of-2.gguf",
    "x-of-00001-of-00002.gguf",
    "plain.gguf",
    "model-00001-of-00003.bin",
    "model-1-of-2.GGUF",
    "m-1-of-2.gguf.gguf",
    "m-1-of-.gguf",
    "-1-of-2.gguf",
    "1-of-2.gguf",
    "m-1-of-2x.gguf",
    "m--1-of-2.gguf",
    "m-1-of-2.gguf ",
    "very-long-model-name-00012-of-00099.gguf",
    "",
    ".gguf",
    "m-0-of-1.gguf",
    "m-1-of-0.gguf",
]


def discover_cases():
    """每条：tag -> (要传进去的路径构造, )"""
    return {
        "ok_shard_middle": FIX / "d_ok" / "m-00002-of-00003.gguf",
        "ok_directory": FIX / "d_ok",
        "plain_file": FIX / "d_plain" / "plain.gguf",
        "two_models": FIX / "d_two" / "m-00001-of-00002.gguf",
        "two_models_dir": FIX / "d_two",
        "missing_middle": FIX / "d_gap" / "m-00001-of-00003.gguf",
        "missing_first": FIX / "d_gap_first" / "m-00002-of-00003.gguf",
        "empty_dir": FIX / "d_empty",
        "other_total_ignored": FIX / "d_othertotal" / "m-00001-of-00003.gguf",
        "greedy_stem": FIX / "d_greedy" / "a-b-00001-of-00002.gguf",
        "nested": FIX / "d_nested" / "n" / "n-00002-of-00002.gguf",
        "single_shard": FIX / "d_single",
        "unpadded": FIX / "d_unpadded" / "u-2-of-3.gguf",
        "noise_ignored": FIX / "d_noise" / "m-00002-of-00003.gguf",
        "nonexistent_file": FIX / "d_empty" / "ghost-00001-of-00002.gguf",
        "nonexistent_dir": FIX / "no_such_dir",
    }


INDEX_SPECS = {
    "i_ok": dict(
        paths=["s1.gguf", "s2.gguf"],
        parts={
            "s1.gguf": dict(metadata={"split.count": 2, "split.no": 0},
                            tensors=["blk.0.attn", "blk.1.attn"], tag="S1"),
            "s2.gguf": dict(metadata={"split.count": 2, "split.no": 1},
                            tensors=["blk.2.attn", "blk.0.feed"], tag="S2"),
        },
        probe_names=["blk.0.attn", "blk.1.attn", "blk.2.attn", "blk.9.nope"],
        prefixes=["blk.0", "attn", "", "zzz"],
    ),
    "i_dup_tensor": dict(
        paths=["s1.gguf", "s3.gguf"],
        parts={
            "s1.gguf": dict(metadata={"split.count": 2, "split.no": 0},
                            tensors=["blk.0.attn", "same"], tag="S1"),
            "s3.gguf": dict(metadata={"split.count": 2, "split.no": 1},
                            tensors=["same"], tag="S3"),
        },
    ),
    "i_no_paths": dict(paths=[], parts={}),
    "i_count_disagree": dict(
        paths=["s1.gguf", "s2.gguf"],
        parts={
            "s1.gguf": dict(metadata={"split.count": 2, "split.no": 0}, tensors=["a"], tag="S1"),
            "s2.gguf": dict(metadata={"split.count": 3, "split.no": 1}, tensors=["b"], tag="S2"),
        },
    ),
    "i_count_wrong": dict(
        paths=["s1.gguf", "s2.gguf"],
        parts={
            "s1.gguf": dict(metadata={"split.count": 3, "split.no": 0}, tensors=["a"], tag="S1"),
            "s2.gguf": dict(metadata={"split.count": 3, "split.no": 1}, tensors=["b"], tag="S2"),
        },
    ),
    "i_count_missing": dict(
        paths=["s1.gguf", "s2.gguf"],
        parts={
            "s1.gguf": dict(metadata={}, tensors=["a"], tag="S1"),
            "s2.gguf": dict(metadata={}, tensors=["b"], tag="S2"),
        },
    ),
    "i_splitno_dup": dict(
        paths=["s1.gguf", "s2.gguf"],
        parts={
            "s1.gguf": dict(metadata={"split.count": 2, "split.no": 0}, tensors=["a"], tag="S1"),
            "s2.gguf": dict(metadata={"split.count": 2, "split.no": 0}, tensors=["b"], tag="S2"),
        },
    ),
    "i_splitno_missing": dict(
        paths=["s1.gguf", "s2.gguf"],
        parts={
            "s1.gguf": dict(metadata={"split.count": 2}, tensors=["a"], tag="S1"),
            "s2.gguf": dict(metadata={"split.count": 2}, tensors=["b"], tag="S2"),
        },
    ),
    "i_three_shards": dict(
        paths=["s1.gguf", "s2.gguf", "s4.gguf"],
        parts={
            "s1.gguf": dict(metadata={"split.count": 3, "split.no": 0}, tensors=["t.c", "t.a"], tag="S1"),
            "s2.gguf": dict(metadata={"split.count": 3, "split.no": 1}, tensors=["t.b"], tag="S2"),
            "s4.gguf": dict(metadata={"split.count": 3, "split.no": 2}, tensors=["t.z"], tag="S4"),
        },
        probe_names=["t.a", "t.b", "t.z", "t.c"],
        prefixes=["t.", "t.b"],
    ),
}


CLOSE_SPECS = {
    "c_no_close": dict(
        paths=["c1.gguf", "c2.gguf"],
        parts={
            "c1.gguf": dict(metadata={"split.count": 2, "split.no": 0},
                            tensors=["a"], tag="C1", closable=False),
            "c2.gguf": dict(metadata={"split.count": 2, "split.no": 1},
                            tensors=["b"], tag="C2", closable=False),
        },
    ),
    "c_closable": dict(
        paths=["c1.gguf", "c2.gguf"],
        parts={
            "c1.gguf": dict(metadata={"split.count": 2, "split.no": 0},
                            tensors=["a"], tag="C1", closable=True),
            "c2.gguf": dict(metadata={"split.count": 2, "split.no": 1},
                            tensors=["b"], tag="C2", closable=True),
        },
    ),
}


def probe_close(mod, spec):
    """``close()`` 的两个分支。

    ``probe_index`` 走的是 ``FakeGGUFIndex``（没有 ``close``），所以 ``closed``
    恒为 false——那只覆盖了 ``getattr(part, "close", None) is None`` 的跳过分支。
    要覆盖「窄化成功、真的调下去」必须换成 ``open_part``，它按档案的
    ``closable`` 决定给不给 ``close()``。Aether 侧对应 ``part as? Closable``。
    """
    for name, profile in spec["parts"].items():
        part(name, **profile)
    for path in spec["paths"]:
        PARTS[path]["closed"] = False
    built = record(lambda: mod.SplitGGUFIndex(spec["paths"], use_mmap=False))
    if "error" in built:
        return built
    index = built["ok"]
    out = {"close_error": None}
    try:
        index.close()
    except BaseException as exc:                       # noqa: BLE001
        out["close_error"] = type(exc).__name__
    out["closed"] = [PARTS[p]["closed"] for p in spec["paths"]]
    for path in spec["paths"]:
        PARTS[path]["closed"] = False
    return out


def probe_index(mod, spec):
    """对一个 SplitGGUFIndex 用例，把可观察面全取一遍。

    构造失败 = 整例失败；构造成功之后每个探针各自 ``record``，
    这样「哪些张量查得到、哪些抛 KeyError」都能独立记录。
    """
    built = record(lambda: mod.SplitGGUFIndex(spec["paths"], use_mmap=False))
    if "error" in built:
        for path in spec["paths"]:
            PARTS[path]["closed"] = False
        return built

    index = built["ok"]
    out = {
        "shard_count": index.shard_count,
        "len": len(index),
        "version": index.version,
        "metadata_keys": sorted(index.metadata),
        "tensor_names": index.tensor_names(),
        "stats": {
            "shards": index.stats()["shards"],
            "tensors": index.stats()["tensors"],
            "paths": [norm(p) for p in index.stats()["paths"]],
        },
    }
    out["prefixes"] = {p: index.tensor_names(p) for p in spec.get("prefixes", [])}
    out["owner"] = {
        n: record(lambda name=n: index.tensor_owner(name))
        for n in spec.get("probe_names", [])
    }
    out["tensor"] = {
        n: record(lambda name=n: index.tensor(name))
        for n in spec.get("probe_names", [])
    }
    out["read"] = {
        n: record(lambda name=n: index.read_tensor(name))
        for n in spec.get("probe_names", [])
    }
    out["expert"] = {
        n: record(lambda name=n: index.expert_tensor(name, 7))
        for n in spec.get("probe_names", [])
    }
    out["tensor_owner_missing"] = record(lambda: index.tensor_owner("ghost"))
    out["tensor_missing"] = record(lambda: index.tensor("ghost"))
    out["read_missing"] = record(lambda: index.read_tensor("ghost"))
    out["expert_missing"] = record(lambda: index.expert_tensor("ghost", 0))
    # metadata 是浅拷贝：改索引上的不影响分片
    index.metadata["injected"] = 1
    out["metadata_copy_isolated"] = "injected" not in index.parts[0].metadata
    index.close()
    out["closed"] = [PARTS[p]["closed"] for p in spec["paths"]]
    for path in spec["paths"]:
        PARTS[path]["closed"] = False
    return out


def main():
    mod = load_module()
    mod.GGUFIndex = FakeGGUFIndex

    build_fixtures()

    expected = {
        "shard_names": {},
        "discover": {},
        "index": {},
        "close": {},
        "open": {},
        "user_defined_error": {},
    }

    # 1. 纯字符串：分片名解析
    for name in SHARD_NAMES:
        match = mod._SHARD_RE.match(name)
        if match is None:
            expected["shard_names"][name] = None
        else:
            expected["shard_names"][name] = [
                match.group("stem"), match.group("number"), match.group("total")
            ]

    # 2. 文件系统：发现分片
    for tag, path in discover_cases().items():
        result = record(lambda p=path: [norm(x) for x in mod.discover_split_shards(p)])
        expected["discover"][tag] = result

    # 3. 分片索引
    for tag, spec in INDEX_SPECS.items():
        for name, profile in spec["parts"].items():
            part(name, **profile)
        expected["index"][tag] = probe_index(mod, spec)

    # 3b. close()：只有这里换成 open_part，才拿得到带 close() 的分片
    mod.GGUFIndex = open_part
    for tag, spec in CLOSE_SPECS.items():
        expected["close"][tag] = probe_close(mod, spec)
    mod.GGUFIndex = FakeGGUFIndex

    # 4. open_gguf
    part("s1.gguf", metadata={"split.count": 2, "split.no": 0}, tensors=["a"], tag="S1")
    part("s2.gguf", metadata={"split.count": 2, "split.no": 1}, tensors=["b"], tag="S2")
    part("plain.gguf", tensors=["dense.w"], tag="PLAIN")

    open_cases = {
        "open_dir": (FIX / "d_ok", "d_ok"),
        "open_shard": (FIX / "d_ok" / "m-00001-of-00003.gguf", "d_ok"),
        "open_plain": (FIX / "d_plain" / "plain.gguf", "d_plain"),
        "open_two_models": (FIX / "d_two", "d_two"),
    }
    for tag, (path, _label) in open_cases.items():
        def run(p=path):
            opened = mod.open_gguf(p, use_mmap=False)
            if isinstance(opened, mod.SplitGGUFIndex):
                return {
                    "kind": "split",
                    "shard_count": opened.shard_count,
                    "tensor_names": opened.tensor_names(),
                    "paths": [norm(x) for x in opened.paths],
                }
            return {"kind": "single", "tensor_names": opened.tensor_names()}
        expected["open"][tag] = record(run)

    # 5. 异常层级
    def hierarchy():
        return {
            "split_is_gguf": issubclass(mod.SplitGGUFError, GGUFError),
            "gguf_is_runtime": issubclass(GGUFError, RuntimeError),
            "caught_as_gguf": _catch_as_gguf(mod),
        }
    expected["user_defined_error"] = hierarchy()

    OUT.write_text(json.dumps(expected, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写出 {OUT}")
    print("  shard_names =", len(expected["shard_names"]))
    print("  discover    =", len(expected["discover"]))
    print("  index       =", len(expected["index"]))
    print("  close       =", len(expected["close"]))
    print("  open        =", len(expected["open"]))


def _catch_as_gguf(mod):
    try:
        mod.SplitGGUFIndex([], use_mmap=False)
    except GGUFError:
        return True
    except BaseException:                              # noqa: BLE001
        return False
    return False


if __name__ == "__main__":
    main()
