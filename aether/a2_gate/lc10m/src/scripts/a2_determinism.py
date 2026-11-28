"""Is bounded prefill deterministic on the A2?  Where does a second run first differ?

Runs the same prefill three times in one process - twice through the resident
``DeepSeekLongContext`` and once through ``StreamingLongContext`` (no resume) - and records
a checksum of every layer's queries for every block (the ``observe`` hook of ``_run``).
Prints the first (block, layer) where runs disagree, if any.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from needle_longctx import MODELS  # noqa: E402

from deepinfer.longctx_suite import haystack_tokens  # noqa: E402
from deepinfer.moe.deepseek_longctx import DeepSeekLongContext  # noqa: E402
from deepinfer.moe.deepseek_v2_runtime import DeepSeekV2LiteGGUFRuntime  # noqa: E402
from deepinfer.moe.latent_mla import DualChunkPositions  # noqa: E402
from deepinfer.moe.streaming_longctx import StreamingLongContext  # noqa: E402


def digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12]


def run(session, document, *, streamed: bool) -> dict:
    sums: dict[str, str] = {}

    def observe(index, q_nope, q_pe_raw, block_start, regions):
        sums[f"{block_start}:{index}"] = digest(q_nope) + digest(q_pe_raw)

    ids = torch.as_tensor(document, dtype=torch.long)
    logits = None
    for block_start, block_length in session._blocks(0, ids.numel()):
        slot = session.cache.length
        logits = session._run(ids[block_start : block_start + block_length], block_start, context=None,
                              progress=None, observe=observe, bounded=True)
        session.next_position = block_start + block_length
        if streamed:
            session.cache.commit(slot, block_length)
    torch.cuda.synchronize()
    sums["logits"] = digest(logits)
    return sums


def first_difference(a: dict, b: dict) -> str | None:
    for key in a:
        if a[key] != b.get(key):
            return key
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", default="/opt/diq/models/coder-v2-lite")
    parser.add_argument("--meta-root", default="/opt/diq/meta")
    parser.add_argument("--haystack-root", default=os.path.dirname(os.__file__))
    parser.add_argument("--tokens", type=int, default=131072)
    parser.add_argument("--encode-window", type=int, default=16384)
    parser.add_argument("--kv-dir", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    gguf, meta, trained = MODELS["coder"]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(args.meta_root, meta), trust_remote_code=True)
    document = [tok.bos_token_id] + haystack_tokens(tok, args.haystack_root, args.tokens - 1)
    rt = DeepSeekV2LiteGGUFRuntime(
        os.path.join(args.models_dir, gguf), meta_dir=os.path.join(args.meta_root, meta), device="cuda:0", verbose=False,
    )
    rt.expert_store.clear_gpu_cache()
    rt.expert_store.set_gpu_cache_active(False)
    positions = DualChunkPositions(trained, trained * 3 // 4, -1)
    runs = {}
    for name in ("resident_a", "resident_b", "streamed"):
        if name == "streamed":
            shutil.rmtree(args.kv_dir, ignore_errors=True)
            session = StreamingLongContext(rt, capacity=len(document) + 2048, directory=args.kv_dir, kv_dtype="fp8",
                                           positions=positions, encode_window=args.encode_window)
        else:
            session = DeepSeekLongContext(rt, capacity=len(document) + 8, kv_dtype="fp8", positions=positions,
                                          encode_window=args.encode_window)
        runs[name] = run(session, document, streamed=name == "streamed")
        if name == "streamed":
            session.close()
        del session
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print(f"{name}: logits {runs[name]['logits']}", flush=True)
    report = {
        "a_vs_b": first_difference(runs["resident_a"], runs["resident_b"]),
        "a_vs_streamed": first_difference(runs["resident_a"], runs["streamed"]),
        "b_vs_streamed": first_difference(runs["resident_b"], runs["streamed"]),
        "keys": len(runs["resident_a"]),
    }
    print(json.dumps(report, indent=1), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"report": report, "runs": runs}, handle, indent=1)


if __name__ == "__main__":
    main()
