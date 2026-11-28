"""Dump a GGUF's tokenizer metadata (and the full token list to JSON) for draft/target compatibility checks."""
import json
import sys

from gguf import GGUFReader


def field(reader, name):
    f = reader.fields.get(name)
    if f is None:
        return None
    if len(f.types) and f.types[0].name == "ARRAY":
        return [bytes(f.parts[i]).decode("utf-8", "replace") if f.types[-1].name == "STRING" else f.parts[i].tolist()[0]
                for i in f.data]
    v = f.parts[f.data[0]]
    return bytes(v).decode("utf-8", "replace") if f.types[0].name == "STRING" else v.tolist()[0]


path, out = sys.argv[1], sys.argv[2]
r = GGUFReader(path)
toks = field(r, "tokenizer.ggml.tokens")
types = field(r, "tokenizer.ggml.token_type")
meta = {k: field(r, k) for k in ("general.architecture", "general.name", "tokenizer.ggml.model", "tokenizer.ggml.pre",
                                 "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
                                 "tokenizer.ggml.padding_token_id", "tokenizer.ggml.unknown_token_id",
                                 "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token")}
merges = field(r, "tokenizer.ggml.merges")
print(json.dumps(meta, ensure_ascii=False))
print("n_tokens", len(toks), "n_merges", None if merges is None else len(merges))
print("head", [(i, toks[i], types[i]) for i in range(6)])
print("tail", [(i, toks[i], types[i]) for i in range(50274, min(len(toks), 50284))], "...", toks[-1])
json.dump({"meta": meta, "tokens": toks, "types": types, "merges": merges}, open(out, "w"), ensure_ascii=False)
