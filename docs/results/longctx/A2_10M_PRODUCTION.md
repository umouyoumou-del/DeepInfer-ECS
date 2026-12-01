# NVIDIA A2 (16 GiB) 10M Context Production Verification

Date: 2026-12-01  
Hardware: `NVIDIA A2` (15,356 MiB VRAM, Driver `580.178.04`, PyTorch `2.15.0+cu132`, Triton `3.9`)  
Model: `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` (9.7 GiB GGUF, CPU-GPU MoE offload)

## 1. Regression Suite (41/41 Passed on NVIDIA A2)

```bash
pytest -q \
  tests/moe/test_latent_locate.py \
  tests/moe/test_hierarchical_service.py \
  tests/moe/test_longctx_service.py \
  tests/moe/test_longctx_global.py \
  tests/moe/test_serve_mode.py \
  tests/moe/test_longctx_production.py \
  tests/retrieval/
```

Result: **41 passed in 59.75s**.

## 2. Full-KV Triton Locate Kernel Optimization (NVIDIA A2)

Benchmark (`scripts/bench_10m_production.py --slots 262144 --query-tokens 274`, FP8 KV, 16 heads = 4,384 query rows):

| Configuration | Time / Layer | Speedup | Projected 10M LBM VRAM |
| :--- | :---: | :---: | :---: |
| Legacy (`32×32, w8, s1, fp32 LBM`) | 1.0347 s | 1.00× | 2.55 GiB |
| Production Auto (`auto_kernel_config + bf16 LBM`) | **0.6646 s** | **1.56×** | **1.28 GiB** (-50%) |
| Production Fast (`fast_tile=True + bf16 LBM`) | **0.6277 s** | **1.65×** | **1.28 GiB** (-50%) |

## 3. 10.45M-Token End-to-End Real GPU LLM Inference (NVIDIA A2)

Corpus: `10,446,840 tokens` (37.0 MB, 18,739 chunks, 48.9 MB SQLite WAL FTS5 index, built in `8.2 s`).  
Runtime VRAM: **`2.16 GiB`**, model load `23.59 s`, 10.45M warm start **`1.79 s`**.

| Query Path & Depth | Retrieval | TTFT | Total | Tokens | Verified Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Q1 Open-ended GPU LLM (~1M depth, cold Triton) | 32.39 ms | 14.92 s | 42.58 s | 48 | `UDP port 47812`, `CBOR framing`, `18 hours` |
| Q2 Open-ended GPU LLM (~9.4M depth, warm) | 15.32 ms | **7.94 s** | **26.25 s** | 48 | `preemption_grace_ms = 4250 milliseconds` |
| Q3 Structured fast path (~5.2M depth) | 9.15 ms | — | **0.02 s** | 0 | `8392041` |
| Q4 Repeated query (LRU cache hit) | 0.0 ms | — | **< 1 ms** | 0 | `8392041` (`cache_hit=true`) |

Metrics snapshot: `total_requests=4`, `model_fallbacks=2`, `fast_path_hits=1`, `cache_hits=1`, `errors=0`, `retrieval_p95_ms=32.39`.
