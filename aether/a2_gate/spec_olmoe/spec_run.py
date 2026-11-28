"""OLMoE-1B-7B + a small draft, speculative decoding on the A2, measured through llama.cpp b12170's llama-server.

Every subcommand starts its own llama-server on :8462 and stops it before returning; nothing stays on the GPU.

  target                    tokenise the prompts; OLMoE greedy reference sequences and baseline timings
  greedy MODEL NAME N [C]   greedy N tokens for the first C prompts with MODEL alone (conversion check, speed)
  tau MODEL NAME            teacher forcing: the draft's greedy 8-token proposal at every position of OLMoE's
                            greedy sequences.  Under greedy verification the emitted text is OLMoE's greedy text
                            whatever the draft says, so these match lengths give τ(k) exactly, for every k
  e2e DRAFT NAME K,K,..     OLMoE + DRAFT, llama.cpp draft-simple, fixed k (n-min 0, p-min 0), greedy; k=0 is the
                            target alone under the same flags.  Timings, draft stats, tokens vs the target run
  synth L K,K,.. [MODE]     llama.cpp's synthetic acceptance (--spec-synth-len L, benchmarking only) on OLMoE
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

BIN = "/opt/llama/llama-b12170"
ENV = dict(os.environ, LD_LIBRARY_PATH="/opt/llama/cudart:/opt/llama/llama-b12170")
OLMOE = "/opt/diq/models/olmoe/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf"
RUNS = "/root/di_work/spec/runs"
PORT = 8462
URL = f"http://127.0.0.1:{PORT}"
N_NEW = 128
K_TF = 8
BOS = 50279
PROMPTS = [
    ("chat", "What are three practical tips for staying productive while working from home?"),
    ("explain", "Explain in simple terms why the sky is blue."),
    ("code", "Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation."),
    ("code", "Write a SQL query that returns the ten customers with the highest total order value."),
    ("math", "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Show your reasoning step by step."),
    ("list", "List the eight planets of the solar system in order from the Sun, one per line, with one fact about each."),
]


class Server:
    def __init__(self, model, extra=(), log="server"):
        self.cmd = [f"{BIN}/llama-server", "-m", model, "-ngl", "99", "-fa", "auto", "-c", "4096", "-np", "1",
                    "--host", "127.0.0.1", "--port", str(PORT), *extra]
        self.log_path = f"{RUNS}/{log}.log"

    def __enter__(self):
        self.log = open(self.log_path, "w")
        self.log.write(" ".join(self.cmd) + "\n")
        self.log.flush()
        self.p = subprocess.Popen(self.cmd, env=ENV, stdout=self.log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, start_new_session=True)
        for _ in range(300):
            if self.p.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={self.p.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        return self
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError("llama-server never became healthy")

    def __exit__(self, *exc):
        self.p.terminate()
        try:
            self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.log.close()


def post(path, body, timeout=900):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def complete(ids, n, cache=False):
    res = post("/completion", {"prompt": ids, "n_predict": n, "temperature": 0.0, "top_k": 1, "samplers": ["top_k"],
                               "cache_prompt": cache, "return_tokens": True, "seed": 0})
    return res["tokens"], res.get("timings", {})


def load(name):
    return json.load(open(f"{RUNS}/{name}.json"))


def save(name, obj):
    json.dump(obj, open(f"{RUNS}/{name}.json", "w"))


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def rate(timings):
    n = sum(t["predicted_n"] for t in timings)
    ms = sum(t["predicted_ms"] for t in timings)
    return n / ms * 1e3, n, ms


def cmd_target():
    with Server(OLMOE, log="target_server"):
        prompts = []
        for _, text in PROMPTS:
            ids = post("/tokenize", {"content": f"<|user|>\n{text}\n<|assistant|>\n", "add_special": False})["tokens"]
            prompts.append([BOS] + ids)
        complete(prompts[0], 8)
        seqs, timings = [], []
        for ids in prompts:
            toks, t = complete(ids, N_NEW)
            seqs.append(toks)
            timings.append(t)
        texts = [post("/detokenize", {"tokens": s})["content"] for s in seqs]
    save("target", {"prompts": prompts, "domains": [d for d, _ in PROMPTS], "questions": [q for _, q in PROMPTS],
                    "seqs": seqs, "texts": texts, "timings": timings})
    tps, n, ms = rate(timings)
    print(f"target: {len(prompts)} prompts ({[len(p) for p in prompts]} tokens), generated {[len(s) for s in seqs]}, "
          f"{tps:.2f} tok/s over {n} tokens")
    for d, t in zip([d for d, _ in PROMPTS], texts):
        print(f"  [{d}] {t[:150]!r}")


def cmd_greedy(model, name, n, count):
    prompts = load("target")["prompts"][:count]
    with Server(model, log=f"greedy_{name}_server"):
        complete(prompts[0], 4)
        outs = [complete(p, n) for p in prompts]
    save(f"greedy_{name}", {"tokens": [o[0] for o in outs], "timings": [o[1] for o in outs]})
    tps, tokens, _ = rate([o[1] for o in outs])
    print(f"greedy {name}: {tokens} tokens at {tps:.1f} tok/s; first 8 of each: {[o[0][:8] for o in outs]}")


def cmd_tau(model, name):
    tgt = load("target")
    began = time.perf_counter()
    requests = 0
    with Server(model, log=f"tau_{name}_server"):
        complete(tgt["prompts"][0], 4)
        match = []
        for prompt, seq in zip(tgt["prompts"], tgt["seqs"]):
            m = []
            for p in range(len(seq)):
                draft, _ = complete(prompt + seq[:p], K_TF, cache=True)
                ref = seq[p:p + K_TF]
                n = 0
                while n < min(len(draft), len(ref)) and draft[n] == ref[n]:
                    n += 1
                m.append(n)
                requests += 1
            match.append(m)
    seconds = time.perf_counter() - began
    save(f"tau_{name}", {"match": match, "k_tf": K_TF, "seconds": seconds, "requests": requests})
    flat = [x for m in match for x in m]
    print(f"tau {name}: {requests} positions in {seconds:.0f} s; P(first draft token right) = "
          f"{sum(x >= 1 for x in flat) / len(flat):.3f}")


def spec_args(draft, k):
    return ["-md", draft, "-ngld", "99", "--spec-type", "draft-simple", "--spec-draft-n-max", str(k),
            "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]


def run_prompts(tgt, extra, log):
    with Server(OLMOE, extra, log=log):
        complete(tgt["prompts"][0], 16)
        return [complete(p, N_NEW) for p in tgt["prompts"]]


def summarise(tgt, outs, k):
    timings = [t for _, t in outs]
    tps, n, ms = rate(timings)
    dn = sum(t.get("draft_n", 0) for t in timings)
    da = sum(t.get("draft_n_accepted", 0) for t in timings)
    same = [toks == s for (toks, _), s in zip(outs, tgt["seqs"])]
    diffs = [first_diff(toks, s) for (toks, _), s in zip(outs, tgt["seqs"])]
    cycles = dn / k if k else n
    return {"k": k, "tps": tps, "tokens": n, "ms": ms, "per_prompt_tps": [t["predicted_per_second"] for t in timings],
            "draft_n": dn, "draft_n_accepted": da, "accept_rate": da / dn if dn else None,
            "tau_server": (n / cycles) if (k and cycles) else None, "identical": same, "first_diff": diffs,
            "timings": timings, "tokens_out": [toks for toks, _ in outs]}


def cmd_e2e(draft, name, ks):
    tgt = load("target")
    recs = []
    for k in ks:
        outs = run_prompts(tgt, spec_args(draft, k) if k else [], f"e2e_{name}_k{k}_server")
        r = summarise(tgt, outs, k)
        recs.append(r)
        print(f"e2e {name} k={k}: {r['tps']:.2f} tok/s  drafted {r['draft_n']} accepted {r['draft_n_accepted']}"
              f" ({r['accept_rate'] if r['accept_rate'] is None else round(r['accept_rate'], 3)})  tau~"
              f"{r['tau_server'] if r['tau_server'] is None else round(r['tau_server'], 3)}  identical "
              f"{sum(r['identical'])}/{len(r['identical'])} first_diff {r['first_diff']}", flush=True)
    save(f"e2e_{name}", recs)


def cmd_synth(length, ks, mode, draft):
    tgt = load("target")
    recs = []
    for k in ks:
        extra = ["--spec-synth-len", str(length), "--spec-draft-n-max", str(k), "--spec-draft-n-min", "0",
                 "--spec-draft-p-min", "0"]
        if mode == "draft":
            extra += ["-md", draft, "-ngld", "99", "--spec-type", "draft-simple"]
        elif mode != "none":
            extra += ["--spec-type", mode]
        outs = run_prompts(tgt, extra, f"synth_{mode}_L{length}_k{k}_server")
        r = summarise(tgt, outs, k)
        r.update(mode=mode, length=length)
        recs.append(r)
        print(f"synth mode={mode} L={length} k={k}: {r['tps']:.2f} tok/s drafted {r['draft_n']} accepted "
              f"{r['draft_n_accepted']} tau~{r['tau_server']}", flush=True)
    save(f"synth_{mode}_L{length}", recs)


if __name__ == "__main__":
    os.makedirs(RUNS, exist_ok=True)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "target":
        cmd_target()
    elif cmd == "greedy":
        cmd_greedy(args[0], args[1], int(args[2]), int(args[3]) if len(args) > 3 else 6)
    elif cmd == "tau":
        cmd_tau(args[0], args[1])
    elif cmd == "e2e":
        cmd_e2e(args[0], args[1], [int(x) for x in args[2].split(",")])
    elif cmd == "synth":
        cmd_synth(float(args[0]), [int(x) for x in args[1].split(",")], args[2] if len(args) > 2 else "none",
                  args[3] if len(args) > 3 else None)
    else:
        raise SystemExit(__doc__)
