"""Is an HF tokenizer.json the same tokenizer as the one embedded in a GGUF (vocab ids, merges, pre-tokenizer)?"""
import json
import sys

hf = json.load(open(sys.argv[1]))
gg = json.load(open(sys.argv[2]))
model = hf["model"]
vocab = dict(model["vocab"])
for t in hf.get("added_tokens", []):
    vocab.setdefault(t["content"], t["id"])
by_id = {i: s for s, i in vocab.items()}
toks = gg["tokens"]
n = max(by_id) + 1
diff = [(i, by_id.get(i), toks[i]) for i in range(min(n, len(toks))) if by_id.get(i) != toks[i]]
print("hf model type", model["type"], "hf ids", len(by_id), "max id", n - 1, "gguf tokens", len(toks))
print("id mismatches in common range:", len(diff), diff[:10])
hm = model.get("merges", [])
hm = [" ".join(m) if isinstance(m, list) else m for m in hm]
gm = gg["merges"]
print("merges hf", len(hm), "gguf", len(gm), "identical:", hm == gm)
print("pre_tokenizer", json.dumps(hf.get("pre_tokenizer"))[:300])
print("added", [(t["id"], t["content"], t["special"]) for t in hf.get("added_tokens", [])])
