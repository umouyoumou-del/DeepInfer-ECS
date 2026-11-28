"""Oracle for deepinfer/cli/models.py (P13): exec the original source, dump every observable result.

The module's network side (urllib probe of huggingface.co, huggingface_hub downloads) is replaced by a
deterministic *offline* transport: ``urllib.request.urlopen`` raises and every huggingface_hub function raises
``OSError(OFFLINE)``.  Everything else -- presets, spec parsing, cache lookups (pathlib rglob), the mirror switch
and its message, the HF_ENDPOINT side effect, DownloadError wording, the offline fallback in resolve(), the
SystemExit messages, trained_length's truthiness chain -- runs as the original lines.  aether/cli/models.ae
implements the same offline transport, so the two sides are compared on what the code does when the network
is unavailable (the only behaviour a test can pin down).

Each case declares its environment (HOME, DEEPINFER_CACHE, HF_ENDPOINT; "" stands for unset -- every read in the
module is ``os.environ.get(...)`` used for truthiness) and records the result, the printed lines and HF_ENDPOINT
afterwards.

Run:  python3 -I aether/oracle_cli_models.py   ->  aether/expected_cli_models.json
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import types
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SOURCE = REPO / "deepinfer" / "cli" / "models.py"
OFFLINE = "network access is disabled (offline transport)"


def install_offline_transport() -> None:
    def no_net(*_a, **_k):
        raise OSError(OFFLINE)
    urllib.request.urlopen = no_net
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = no_net
    hub.list_repo_files = no_net
    hub.snapshot_download = no_net
    sys.modules["huggingface_hub"] = hub


def load_module():
    for name in ("deepinfer", "deepinfer.cli"):
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
    mod = types.ModuleType("deepinfer.cli.models")
    mod.__file__ = str(SOURCE)
    sys.modules["deepinfer.cli.models"] = mod
    exec(compile(SOURCE.read_text(encoding="utf-8"), str(SOURCE), "exec"), mod.__dict__)
    return mod


class Fixtures:
    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="oracle-climodels-"))
        self.entries: list[dict] = []

    def dir(self, rel: str) -> None:
        (self.root / rel).mkdir(parents=True, exist_ok=True)
        self.entries.append({"kind": "dir", "path": rel})

    def file(self, rel: str, data: bytes = b"x") -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        self.entries.append({"kind": "bin", "path": rel, "b64": base64.b64encode(data).decode()})

    def link(self, target: str, rel: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, p)
        self.entries.append({"kind": "link", "path": rel, "target": target})

    def scrub(self, s: str) -> str:
        return s.replace(str(self.root), "{ROOT}")

    def abs(self, rel: str) -> str:
        return str(self.root / rel) if rel else str(self.root)


META = ["config.json", "configuration_deepseek.py", "modeling_deepseek.py", "generation_config.json",
        "tokenizer.json", "tokenizer_config.json"]


def build_tree(fx: Fixtures) -> None:
    j = lambda d: json.dumps(d).encode()
    # caches: {ROOT}/cache (no ".cache" component) and {ROOT}/home/.cache/deepinfer (the default root)
    fx.file("cache/models/second-state--DeepSeek-Coder-V2-Lite-Instruct-GGUF/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf")
    fx.file("cache/models/second-state--DeepSeek-Coder-V2-Lite-Instruct-GGUF/DeepSeek-Coder-V2-Lite-Instruct-Q8_0.gguf")
    fx.file("cache/models/second-state--DeepSeek-Coder-V2-Lite-Instruct-GGUF/.cache/huggingface/x-Q5_K_M.gguf")
    fx.file("cache/models/org--sharded/m-Q4_K_M-00001-of-00002.gguf")
    fx.file("cache/models/org--sharded/m-Q4_K_M-00002-of-00002.gguf")
    fx.file("cache/models/org--nested/sub/deeper/n-IQ4_XS.gguf")
    fx.file("cache/models/org--nested/.hidden-IQ4_XS.gguf")
    fx.dir("cache/models/org--dirnamed/d-q6_k.gguf")
    fx.file("real-target/s-Q4_0.gguf")
    # 相对链接按链接所在目录解析：cache/models/org--linked/ 往上三级才是 {ROOT}（首版写成两级，链接是断的，
    # 「不跟随符号链接目录」根本没测到——cli_models 的变异检验抓出来的）
    fx.link("../../../real-target", "cache/models/org--linked/lnk")
    fx.file("cache/models/org--ties/bb-Q4_K_M.gguf")
    fx.file("cache/models/org--ties/aa-Q4_K_M.gguf")
    fx.file("cache/models/org--ties/c-Q4_K_M.gguf")
    for name in META:
        fx.file(f"cache/meta/deepseek-ai--DeepSeek-Coder-V2-Lite-Instruct/{name}", j({"max_position_embeddings": 163840}))
        fx.file(f"cache/meta/org--complete/{name}", j({"rope_scaling": {"original_max_position_embeddings": 4096}}))
    for name in META[:-1]:
        fx.file(f"cache/meta/org--partial/{name}")
    fx.file("home/.cache/deepinfer/models/second-state--DeepSeek-Coder-V2-Lite-Instruct-GGUF/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf")
    # local GGUFs and meta folders for find_meta / resolve
    fx.file("local/a/b/deepseek-coder-v2-lite-instruct-q4_k_m.gguf")
    fx.file("local/a/b/meta/config.json", j({"max_position_embeddings": 32768}))
    fx.file("local/a/b/meta/tokenizer_config.json", b"{}")
    fx.file("local/a/meta/config.json", j({"max_position_embeddings": 1}))
    fx.file("local/a/meta/tokenizer_config.json", b"{}")
    fx.file("local/p/q/plain.gguf")
    fx.file("local/p/meta/config.json", j({"rope_scaling": None, "max_position_embeddings": 0}))
    fx.file("local/p/meta/tokenizer_config.json", b"{}")
    fx.file("local/s/self.gguf")
    fx.file("local/s/config.json", j({"rope_scaling": {"original_max_position_embeddings": 0}, "max_position_embeddings": 8192}))
    fx.file("local/s/tokenizer_config.json", b"{}")
    fx.file("local/none/lonely.gguf")
    fx.file("local/none/meta/config.json", b"{}")                  # tokenizer_config missing: not a meta folder
    fx.dir("local/dirmeta/meta/config.json")
    fx.file("local/dirmeta/meta/tokenizer_config.json", b"{}")
    fx.file("local/dirmeta/x.gguf")
    fx.file("local/chat/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf")
    fx.file("local/chat/meta/config.json", j({"max_position_embeddings": 999}))
    fx.file("local/chat/meta/tokenizer_config.json", b"{}")
    fx.file("local/.gguf")
    # trained_length configs
    tl = {
        "tl_orig": {"rope_scaling": {"original_max_position_embeddings": 4096}, "max_position_embeddings": 163840},
        "tl_null": {"rope_scaling": None, "max_position_embeddings": 32768},
        "tl_empty": {"rope_scaling": {}, "max_position_embeddings": 2048},
        "tl_zero": {"max_position_embeddings": 0},
        "tl_none": {},
        "tl_str": {"max_position_embeddings": "8192"},
        "tl_float": {"max_position_embeddings": 4096.9},
        "tl_bool": {"max_position_embeddings": True},
        "tl_orig0": {"rope_scaling": {"original_max_position_embeddings": 0}, "max_position_embeddings": 777},
        "tl_scal_str": {"rope_scaling": "yarn"},
        "tl_scal_list": {"rope_scaling": [1]},
        "tl_scal_false": {"rope_scaling": False, "max_position_embeddings": 64},
        "tl_list_cfg": [1, 2],
        "tl_badint": {"max_position_embeddings": "12k"},
        "tl_listval": {"max_position_embeddings": [4096]},
    }
    for name, cfg in tl.items():
        fx.file(f"tl/{name}/config.json", j(cfg))


def run_case(fx: Fixtures, env: dict, fn) -> dict:
    for key in ("HOME", "DEEPINFER_CACHE", "HF_ENDPOINT"):
        os.environ[key] = env.get(key, "")
    buf = io.StringIO()
    out: dict = {}
    try:
        with contextlib.redirect_stdout(buf):
            value = fn()
        out["value"] = fx.scrub(render(value))
    except BaseException as e:  # noqa: BLE001 - SystemExit is part of the observable behaviour
        out["error"] = f"{type(e).__name__}:{fx.scrub(str(e))}"
    out["printed"] = [fx.scrub(line) for line in buf.getvalue().splitlines()]
    out["hf_endpoint"] = os.environ.get("HF_ENDPOINT", "")
    return out


def render(v) -> str:
    if v is None:
        return "None"
    if isinstance(v, tuple):
        return "(" + ", ".join(render(x) for x in v) + ")"
    if isinstance(v, Path):
        return "Path:" + str(v)
    if isinstance(v, list):
        return "[" + ", ".join(render(x) for x in v) + "]"
    if hasattr(v, "gguf_repo"):
        return f"Preset({v.name!r}, {v.title!r}, {v.gguf_repo!r}, {v.meta_repo!r}, {v.trained})"
    if hasattr(v, "meta") and hasattr(v, "trained"):
        return f"Model(gguf={render(v.gguf)}, meta={render(v.meta)}, trained={v.trained}, title={v.title!r})"
    if isinstance(v, (int, str)):
        return repr(v)
    raise TypeError(type(v))


def dispatch(m, fx: Fixtures, kind: str, args: list):
    """One case = (kind, args); paths in args carry the {ROOT} placeholder."""
    r = lambda v: v.replace("{ROOT}", str(fx.root)) if isinstance(v, str) else v
    a = [r(x) for x in args]
    if kind == "cache_dir":
        return m.cache_dir()
    if kind == "preset_for":
        return m.preset_for(a[0])
    if kind == "parse_hf":
        return m.parse_hf(a[0])
    if kind == "matching":
        return m._matching(a[0], a[1])
    if kind == "pick_gguf":
        return m.pick_gguf(a[0], a[1])
    if kind == "find_meta":
        return m.find_meta(Path(a[0]))
    if kind == "trained_length":
        return m.trained_length(Path(a[0]), m.PRESETS[a[1]] if a[1] else None)
    if kind == "download_gguf":
        return m.download_gguf(a[0], a[1])
    if kind == "download_meta":
        return m.download_meta(a[0])
    if kind == "resolve":
        return m.resolve(*a)
    raise ValueError(kind)


def main() -> None:
    install_offline_transport()
    m = load_module()
    fx = Fixtures()
    cases: list[dict] = []
    try:
        build_tree(fx)
        fx.file("local/none/deepseek-coder-v2-lite-orphan.gguf")
        R = "{ROOT}"
        home, cache, home_cache = R + "/home", R + "/cache", R + "/home/.cache/deepinfer"
        base = {"HOME": home, "DEEPINFER_CACHE": cache}

        def case(name: str, env: dict, kind: str, args: list) -> None:
            real_env = {k: v.replace(R, str(fx.root)) for k, v in env.items()}
            cases.append({"name": name, "env": env, "kind": kind, "args": args,
                          **run_case(fx, real_env, lambda: dispatch(m, fx, kind, args))})

        consts = {"PRESETS": "{" + ", ".join(f"{k!r}: {render(v)}" for k, v in m.PRESETS.items()) + "}",
                  "META_FILES": repr(list(m.META_FILES)), "DEFAULT_QUANT": m.DEFAULT_QUANT, "MIRROR": m.MIRROR}
        for label, env in (("cache_env", {"HOME": home, "DEEPINFER_CACHE": cache}),
                           ("cache_env_slash", {"HOME": home, "DEEPINFER_CACHE": cache + "//"}),
                           ("cache_env_dot", {"HOME": home, "DEEPINFER_CACHE": cache + "/./x/"}),
                           ("cache_unset", {"HOME": home}),
                           ("cache_home_slash", {"HOME": home + "/"}),
                           ("cache_home_empty", {"HOME": ""}),
                           ("cache_home_root", {"HOME": "/"})):
            case(label, env, "cache_dir", [])
        for text in ("coder", "CODER", "chat", "Chat", "second-state/DeepSeek-Coder-V2-Lite-Instruct-GGUF",
                     "deepseek-coder-v2-lite-instruct-q4_k_m.gguf", "DeepSeek-V2-Lite-Chat-Q8_0.gguf", "v2-lite", "other",
                     "", "CODER-V2-LITE", "x-V2-LITE-CHAT-y", "coder-v2-lite and v2-lite-chat", "İcoder"):
            case("preset_for:" + text, base, "preset_for", [text])
        for spec in ("coder", "coder:Q8_0", "CHAT:q4_k_m", "org/repo", "org/repo:IQ4_XS", "org/repo:", ":Q4", "a:b:c", "",
                     "Coder"):
            case("parse_hf:" + spec, base, "parse_hf", [spec])
        lists = {
            "empty": [], "one": ["a-Q4_K_M.gguf"], "case": ["A-q4_k_m.GGUF", "b-Q4_K_M.gguf"],
            "shards": ["m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf"],
            "mixed": ["sub/x-Q4_K_M.gguf", "README.md", "y-Q4_K_M.gguf.part", "zz-Q4_K_M.gguf", "q4_k_m.gguf"],
            "ties": ["bb-Q4_K_M.gguf", "aa-Q4_K_M.gguf", "c-Q4_K_M.gguf", "dd-Q4_K_M.gguf"],
            "other_quants": ["d/m-Q8_0.gguf", "m-Q8_0.gguf", "n-IQ4_XS.gguf", "notes.txt", "e/m-Q8_0.gguf"],
            "no_gguf": ["README.md", "config.json"],
        }
        for lname, files in lists.items():
            for quant in ("Q4_K_M", "q8_0", "IQ4_XS", ""):
                case(f"matching:{lname}:{quant}", base, "matching", [files, quant])
                case(f"pick:{lname}:{quant}", base, "pick_gguf", [files, quant])
        for rel in ("local/a/b/deepseek-coder-v2-lite-instruct-q4_k_m.gguf", "local/p/q/plain.gguf", "local/s/self.gguf",
                    "local/none/lonely.gguf", "local/dirmeta/x.gguf", "local/missing/m.gguf"):
            case("find_meta:" + rel, base, "find_meta", [R + "/" + rel])
        for name in ("tl_orig", "tl_null", "tl_empty", "tl_zero", "tl_none", "tl_str", "tl_float", "tl_bool", "tl_orig0",
                     "tl_scal_str", "tl_scal_list", "tl_scal_false", "tl_list_cfg", "tl_badint", "tl_listval"):
            case("trained:" + name, base, "trained_length", [R + "/tl/" + name, ""])
        case("trained:preset", base, "trained_length", [R + "/tl/tl_listval", "chat"])
        dl = [
            ("second-state/DeepSeek-Coder-V2-Lite-Instruct-GGUF", "Q4_K_M", base),
            ("second-state/DeepSeek-Coder-V2-Lite-Instruct-GGUF", "q8_0", base),
            ("second-state/DeepSeek-Coder-V2-Lite-Instruct-GGUF", "Q5_K_M", base),          # only under .cache/: miss
            ("org/sharded", "Q4_K_M", base),
            ("org/nested", "IQ4_XS", base),
            ("org/dirnamed", "Q6_K", base),
            ("org/linked", "Q4_0", base),                                                   # symlinked dir: not followed
            ("org/ties", "Q4_K_M", base),
            ("org/absent", "Q4_K_M", base),
            ("org/absent", "Q4_K_M", {**base, "HF_ENDPOINT": "https://example.invalid"}),
            ("second-state/DeepSeek-Coder-V2-Lite-Instruct-GGUF", "Q4_K_M", {"HOME": home}),  # default root has ".cache"
            ("second-state/DeepSeek-Coder-V2-Lite-Instruct-GGUF", "Q4_K_M", {"HOME": home, "DEEPINFER_CACHE": home_cache}),
        ]
        for i, (repo, quant, env) in enumerate(dl):
            case(f"download_gguf[{i}]:{repo}:{quant}", env, "download_gguf", [repo, quant])
        dm = [("deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct", base), ("org/complete", base), ("org/partial", base),
              ("org/partial", {**base, "HF_ENDPOINT": "https://example.invalid"}), ("org/absent", base)]
        for i, (repo, env) in enumerate(dm):
            case(f"download_meta[{i}]:{repo}", env, "download_meta", [repo])
        a = R + "/local/a/b/deepseek-coder-v2-lite-instruct-q4_k_m.gguf"
        empty = {"HOME": home, "DEEPINFER_CACHE": R + "/emptycache"}
        rc = [
            ("model+meta", base, [a, None, R + "/local/p/meta", None]),
            ("model_tilde", base, ["~/../local/p/q/plain.gguf", None, None, None]),
            ("model_tilde_home_slash", {**base, "HOME": home + "/"}, ["~/../local/s/self.gguf", None, None, None]),
            ("model_missing", base, [R + "/local/nope.gguf", None, None, None]),
            ("model_dir_not_file", base, [R + "/local/s", None, None, None]),
            ("model_preset_cached_meta", base, [a, None, None, None]),
            ("model_preset_offline_fallback", empty, [a, None, None, None]),
            ("model_preset_offline_no_meta", empty, [R + "/local/none/deepseek-coder-v2-lite-orphan.gguf", None, None, None]),
            ("model_chat_preset_offline", empty, [R + "/local/chat/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf", None, None, None]),
            ("model_no_preset_find_meta", base, [R + "/local/s/self.gguf", None, None, None]),
            ("model_no_preset_no_meta", base, [R + "/local/none/lonely.gguf", None, None, None]),
            ("model_dotname", base, [R + "/local/.gguf", None, None, None]),
            ("model_meta_hf", base, [R + "/local/s/self.gguf", None, None, "org/complete"]),
            ("model_meta_hf_offline", base, [R + "/local/s/self.gguf", None, None, "org/partial"]),
            ("model_meta_tilde", base, [R + "/local/s/self.gguf", None, "~/../local/p/meta", None]),
            ("hf_coder_cached", base, [None, "coder", None, None]),
            ("default_coder", base, [None, None, None, None]),
            ("empty_strings", base, ["", "", "", ""]),
            ("hf_repo_quant", base, [None, "org/nested:IQ4_XS", None, "org/complete"]),
            ("hf_repo_no_meta", base, [None, "org/nested:IQ4_XS", None, None]),
            ("hf_miss", base, [None, "org/absent:Q4_K_M", None, None]),
            ("hf_preset_by_repo", base, [None, "second-state/DeepSeek-Coder-V2-Lite-Instruct-GGUF:Q8_0", None, None]),
            ("hf_quant_dir_meta_local", base, [None, "org/dirnamed:Q6_K", R + "/local/p/meta", None]),
            ("hf_default_root_quirk", {"HOME": home}, [None, "coder", None, None]),
        ]
        os.chdir(str(fx.root / "home"))
        for name, env, args in rc:
            case("resolve:" + name, env, "resolve", args)
        data = {
            "meta": {"source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(), "python": sys.version.split()[0],
                     "offline_message": OFFLINE},
            "fixtures": fx.entries,
            "constants": consts,
            "cases": cases,
        }
    finally:
        os.chdir(str(HERE))
        shutil.rmtree(fx.root, ignore_errors=True)
    out = HERE / "expected_cli_models.json"
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out.relative_to(REPO)}  ({len(text.encode())} bytes, sha256 "
          f"{hashlib.sha256(text.encode()).hexdigest()[:16]})  cases={len(cases)}")


if __name__ == "__main__":
    main()
