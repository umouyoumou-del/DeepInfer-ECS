# OLMoE decode on the A2 — measured, 2026-11-27

First MoE run on the A2 node. Purpose: find out whether an MoE model, whose per-token
weight traffic scales with *active* rather than *total* parameters, can reach the 300 tok/s
single-request target that a dense 9B cannot.

**Answer: no — not on this card.** 51.4 tok/s at the production setting (top_k=8), 121.3 tok/s
at top_k=1. The card's 175 GB/s peak puts a hard ceiling of 236 tok/s on any model that reads
0.741 GB per token, so 300 is unreachable at top_k=8 regardless of kernel quality.

But the MoE bet itself was right, and the numbers say why: per byte of weight traffic, MoE
delivers 2.7x the tokens of the dense 9B. The problem is that the A2 does not have the bytes.

---

## 1. Environment

| item | value |
|---|---|
| GPU | NVIDIA A2, 15356 MiB, GA107, 40 SM |
| VM | 18 vCPU (QEMU Virtual CPU), 20 GiB RAM, PCIe passthrough `0000:04:00.0` |
| torch | 2.15.0+cu132, CUDA 13.2 |
| python | 3.12.3 (`/opt/diq/venv`) |
| model | `OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf`, 4213513024 bytes |
| bench | `scripts/bench_olmoe_decode.py`, 16 layers (all), prompt `[510,5347,273,6181,310]` |
| VRAM at load | 4.82 GiB (packed experts + fp16 dense) |

Start state: `deepinfer-nyx` and `nyx-gate` inactive+disabled, VRAM free, `qwenjev` left
running as required.

## 2. Bandwidth calibration (new, this run)

Measured on the A2 directly rather than assumed from spec.

| probe | result | note |
|---|---:|---|
| pure read (3 GiB sum) | **175.0 GB/s** | hardware peak |
| copy (read+write) | 167.6 GB/s | matches the earlier 167 figure — that was a copy number, not a read number |
| **GEMV, decode shape (1x1024)** | **113.8 GB/s** | cuBLAS reaches only 65% of peak at M=1 |

Decode issues one GEMV per weight matrix, so **113.8 GB/s — not 175 — is the honest reference
for a dense model**. Every MoE number below is reported against both.

## 3. Bytes per token, from GGUF metadata

Computed offline from the tensor index (`moe_bytes.py`), no weights loaded. `token_embd` is
counted as one row (the lookup), not the whole block — getting this wrong inflates dense by
~200 MB and was corrected mid-analysis.

| accounting | dense | experts | total |
|---|---:|---:|---:|
| `full_quant` — every weight at its stored Q4_K/Q6_K width | 253 MB | 488 MB | **0.741 GB** |
| `packed` — experts packed Q4_K/Q6_K, dense still fp16 | 752 MB | 488 MB | **1.239 GB** |
| `all_fp16` — the old reference path | 747 MB | 1611 MB | **2.358 GB** |

The first two reproduce §37's measured figures exactly (llama.cpp 0.741, DeepInfer 1.239),
which validates the metadata model well enough to predict new configurations with it.

The gap between rows 1 and 2 is entirely dense: embed + lm_head + q/k/v/o held at fp16.
That is the same 0.5 GB gap §37 identified as the whole llama.cpp-vs-DeepInfer difference,
and `--mode fused` closes it.

## 4. Mode and kernel matrix (16 layers, top_k=8)

```
L=16 top_k=8 eager  gemv     step  41.73 ms  host 39.72  gpu  23.20   23.96 tok/s  1.239 GB/token
L=16 top_k=8 eager  grouped  step  77.56 ms  host 44.49  gpu  75.57   12.89 tok/s  1.239 GB/token
L=16 top_k=8 graph  gemv     step  22.78 ms  host  0.11  gpu  22.75   43.90 tok/s  1.239 GB/token
L=16 top_k=8 graph  grouped  step  74.90 ms  host  0.12  gpu  74.87   13.35 tok/s  1.239 GB/token
L=16 top_k=8 fused  fused    step  19.45 ms  host  0.06  gpu  19.43   51.42 tok/s  0.741 GB/token
```

Three things worth keeping:

1. **CUDA Graph removes the host entirely.** `step 22.78` vs `host 0.11` — the host is 0.5%
   of the step. On the 3050 (§35) the host was the limit; here the 18 QEMU vCPUs would have
   been a 40 ms/token anchor in eager mode, and graph makes them irrelevant. This is the single
   most portable result in the run.
2. **The grouped expert kernel is a dead end on this card** — 3.3x slower than the warp-per-row
   GEMV, exactly as the `packed_gemv.py` docstring predicted for pointer-grouped layouts.
3. **`fused` already packs dense.** 0.741 GB/token, not 1.239. But it only buys 17% over graph
   (22.78 → 19.45 ms) while cutting 40% of the bytes. Section 6 explains why.

Correctness: all `gemv` variants produce byte-identical token streams across eager/graph/fused.
The `grouped` runs diverge at token 9 — a pre-existing kernel difference, not a graph artifact,
and moot given its speed.

## 5. top_k sweep — the bandwidth proof

Same 16 layers, graph and fused, top_k walked 8→1. Expert bytes are linear in top_k
(61 MB per expert per token), dense is fixed.

| top_k | GB/token | graph step | graph tok/s | fused step | fused tok/s |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.741 (fused) / 1.239 (graph) | 22.81 ms | 43.84 | 19.46 ms | 51.39 |
| 6 | 0.619 / 1.118 | 19.10 ms | 52.34 | 16.26 ms | 61.49 |
| 4 | 0.497 / 0.996 | 16.05 ms | 62.29 | 13.08 ms | 76.45 |
| 2 | 0.375 / 0.874 | 13.13 ms | 76.17 | 9.87 ms | 101.32 |
| 1 | 0.314 / 0.813 | 11.59 ms | 86.25 | 8.24 ms | 121.31 |

**A 34% byte reduction produces a 97% throughput gain.** Throughput tracks bytes, not
instruction count. This is the exact opposite of the §33 result (where top_k 1→8 changed bytes
8x with no throughput change because that configuration was instruction-bound), and it matters:
it means the remaining optimisations here are bandwidth optimisations, and there is no hidden
instruction ceiling waiting to be lifted.

The fused column is even cleaner. Effective bandwidth at each of the five points:

```
top_k=8  0.741/0.01946 = 38.1 GB/s
top_k=6  0.619/0.01626 = 38.1 GB/s
top_k=4  0.497/0.01308 = 38.0 GB/s
top_k=2  0.375/0.00987 = 38.0 GB/s
top_k=1  0.314/0.00824 = 38.1 GB/s
```

Constant to three digits, with a zero intercept. `time = bytes / 38.1 GB/s` predicts every
point in the table. There is no fixed per-step overhead at all.

## 6. Where the 38.1 GB/s goes

Solving the two-point systems separates the two halves of the model:

| path | dense | experts |
|---|---:|---:|
| `graph` (dense fp16, expert packed) | **75.3 GB/s** | **38.1 GB/s** |
| `fused` (dense packed, expert packed) | **38.1 GB/s** | **38.1 GB/s** |

So the packed-GEMV kernel runs at 38.1 GB/s on this card no matter what it is fed — 22% of the
175 GB/s peak — while the fp16 dense path reaches 75.3 GB/s, 43% of peak.

Packing dense cuts its bytes by 66% (0.752 → 0.253 GB) but drops its bandwidth by 49%
(75.3 → 38.1), so the net dense saving is only 33% in time: 9.99 ms → 6.64 ms. That 3.35 ms is
the entire 17% win from `fused`.

Two readable causes, both expected on a 40-SM GA107:

- **warp-per-row does too little work per byte.** `_WARPS=8`, one warp per output row, 144 bytes
  read per row for a single dot product. Arithmetic intensity is ~1 flop/byte, so the kernel is
  pure load latency and depends on having enough rows in flight to cover it.
- **expert slabs are small and scattered.** At top_k=8 the 0.488 GB per token is 8 slabs per
  layer of ~3.8 MB each, chosen by router. Grid `(ceil(out_features/8), top_k)` = e.g.
  `(256, 8)` fills 2048 blocks, which is enough — but each block touches a different slab, so
  L2 reuse across the top_k dimension is zero and every byte is a cold DRAM read.

The dense half of `graph` reaching 75.3 GB/s shows the hardware can do better than 38.1 when
the working set is contiguous and larger. The 2x gap is the kernel, not the memory system.

## 7. 300 tok/s — the verdict

Requirement: `bytes_per_token x 300` of *effective* bandwidth.

| config | GB/token | bandwidth needed | A2 ceiling at 175 GB/s |
|---|---:|---:|---:|
| dense 9B Q4 | 5.78 | 1734 GB/s | 30.3 tok/s |
| OLMoE graph top_k=8 | 1.239 | 372 GB/s | 141 tok/s |
| **OLMoE fused top_k=8** | **0.741** | **222 GB/s** | **236 tok/s** |
| OLMoE fused top_k=6 | 0.619 | 186 GB/s | 283 tok/s |
| OLMoE fused top_k=4 | 0.497 | 149 GB/s | 352 tok/s |

**At top_k=8, 300 tok/s needs 222 GB/s. The A2 peaks at 175 GB/s on a pure-read probe. It is
not a kernel problem — the card cannot deliver the bytes, and no amount of tuning changes that.**
The absolute ceiling for OLMoE-Q4 on this GPU is 236 tok/s, and that assumes 100% of peak with
zero overhead.

What the current implementation actually delivers against that ceiling:

| assumption | tok/s |
|---|---:|
| 175 GB/s (hardware peak, unreachable in practice) | 236.2 |
| 113.8 GB/s (measured GEMV) | 153.6 |
| 75.3 GB/s (measured `graph` dense — best any path achieves) | 101.6 |
| **38.1 GB/s (measured `fused`, all top_k)** | **51.4** |

Cross-check against the 4080S, which measured 247.58 tok/s on the same model at 4.04 ms:
`0.741/0.00404 = 183 GB/s`. The 4080S reaches 183 where the A2 reaches 38.1 — a 4.8x ratio
against a 4.2x hardware bandwidth ratio. **The kernel is not differentially bad on the A2; it
scales with the card.** The A2 is simply 4.8x short of the silicon, and 300 tok/s needs
222 GB/s, which the 4080S already exceeds.

### Consequences

- **300 tok/s single-request is out of reach on the A2 for any 7B-class MoE at Q4.** The only
  way past it is to read fewer bytes: top_k=4 gets the requirement down to 149 GB/s, inside the
  card's peak — but only at 100% efficiency, and measured efficiency is 38.1/175 = 22%.
- **MoE still wins decisively over dense on the same card.** Dense 9B: 5.78 GB/token, ceiling
  30.3 tok/s, realised ~29. OLMoE fused: 0.741 GB/token, realised 51.4 — **1.8x the throughput
  from 7.8x fewer bytes per token.** Per GB of weight traffic MoE yields 69 tok/s/GB against
  dense's 5.0. The direction was right; the card is the constraint.
- **The next 2x is in the expert kernel, not the model.** Lifting packed GEMV from 38.1 to the
  75.3 GB/s the fp16 dense path already achieves would give 0.741/75.3 → 101.6 tok/s. That is
  a kernel target with a known reference point on the same hardware, not a hardware target.

## 8. Reproduce

```bash
# on the A2
export PYTHONPATH=/root/di_work/src PATH=/opt/diq/venv/bin:$PATH
M=/opt/diq/models/olmoe/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf

python scripts/bench_olmoe_decode.py --gguf "$M" --layers 16 --top-k 8 \
  --mode eager graph fused --expert-kernel gemv --max-new-tokens 32 --repeats 5

python scripts/bench_olmoe_decode.py --gguf "$M" --layers 16 --top-k 8 6 4 2 1 \
  --mode fused --max-new-tokens 32 --repeats 5
```

Raw records: `/root/di_work/olmoe_a2_full.json`, `olmoe_a2_topk.json`,
`olmoe_a2_fused_topk.json`.

## 9. Operational notes

- **`setsid nohup`, not `nohup`.** The guest agent kills the exec's process group on return;
  a plain `nohup` child still belongs to it and dies with it. `dev.py bg` was fixed for this.
- **Never run a filesystem-wide scan through qemu-ga.** Two `find /` invocations killed the
  agent outright, each costing a full VM reboot and leaving `:10443` (which whitelists only
  `agent/exec`) deadlocked. Short commands, or `setsid nohup` plus a log file.
- `:8006` is the PVE API and works with full permissions; `:22` on the public IP is the *host's*
  sshd, not the guest's — the guest sits on `10.227.8.233/20` and is not reachable by SSH.
