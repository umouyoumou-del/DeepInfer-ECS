"""A2 GPU 生产级 300 TPS 基准测试与验收门禁脚本。

在 A2 GPU 机器上运行（通过 ~/a2ctl/a2）：
    # 1. 使用真实模型权重运行
    python3 scripts/bench_300tps_production.py \
        --model /path/to/target_model \
        --draft-model /path/to/draft_model \
        --max-new-tokens 128 \
        --target-tps 300 \
        --out docs/results/a2_300tps_production.json

    # 2. 使用 CUDA 合成同构模型验证生产调度器三条路径（零外部权重依赖）
    python3 scripts/bench_300tps_production.py \
        --synthetic-cuda \
        --max-new-tokens 64 \
        --out docs/results/a2_300tps_synthetic_cuda.json

对比三条路径：
1. baseline:     SpecPagedScheduler(draft_model=None)（纯解码对照）
2. fixed_spec:   SpecPagedScheduler(draft_model=draft, num_speculative_tokens=4, adaptive_policy=False)
3. prod_300tps:  SpecPagedScheduler(draft_model=draft, num_speculative_tokens=8,
                                    adaptive_policy=True, enable_ngram=True,
                                    fallback_on_draft_error=True)

输出单用户 TPS、P50/P95/P99 TPOT（ms）、平均接受长度 τ、接受率 α、
n-gram 命中轮次、冷却跳过次数以及贪心输出逐 token 一致性校验结果。
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from pathlib import Path
from typing import Any

WORKLOADS = [
    ("general", "请用简洁的中文介绍一下分布式推理系统中分页 KV Cache 与投机解码协同加速的核心原理。"),
    ("code", "请用 Python 实现一个带 LRU 淘汰和线程安全锁的 KV Cache 块分配器：\n```python\nclass BlockAllocator:\n"),
    ("math", r"证明对任意正实数 a, b, c，有 \frac{a}{b+c} + \frac{b}{c+a} + \frac{c}{a+b} \geq \frac{3}{2}。"),
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((pct / 100.0) * (len(xs) - 1)))))
    return xs[idx]


def _build_synthetic_cuda_runtime(device: str = "cuda"):
    """Build a realistic fp16 Qwen2 target + matched draft pair on CUDA."""
    import torch

    from deepinfer.attrdict import AttrDict
    from deepinfer.model_executor.models.qwen2 import Qwen2ForCausalLM

    dev = torch.device(device)
    cfg = AttrDict(
        num_hidden_layers=12,
        hidden_size=512,
        intermediate_size=1536,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        vocab_size=2048,
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=True,
        attention_dropout=0.0,
        hidden_act="silu",
        tie_word_embeddings=True,
        use_sliding_window=False,
        sliding_window=None,
        window_size=(-1, -1),
    )
    torch.manual_seed(42)
    target = Qwen2ForCausalLM(cfg).to(device=dev, dtype=torch.float16).eval().requires_grad_(False)
    draft = copy.deepcopy(target).eval().requires_grad_(False)

    class _BenchTokenizer:
        eos_token_id = -1

        def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            return str(messages[0]["content"])

        def __call__(self, prompt: str, return_tensors: str = "pt"):
            ids = [((ord(ch) * 31 + i) % (cfg.vocab_size - 2)) + 1 for i, ch in enumerate(prompt[:32])]
            if not ids:
                ids = [1, 2, 3, 4]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        def encode(self, text: str) -> list[int]:
            return [int(x) for x in text.split() if x.isdigit()]

        def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
            return " ".join(str(int(t)) for t in token_ids)

    class _BenchRuntime:
        max_cache = 512

        def __init__(self) -> None:
            self.model = target
            self.device = dev
            self.tokenizer = _BenchTokenizer()

        def _sample(self, logits, temperature=0.0, top_p=0.95, top_k=50) -> int:
            return int(logits.argmax().item())

    return _BenchRuntime(), draft


def run_mode(
    runtime: Any,
    draft_model: Any | None,
    mode: str,
    *,
    max_new_tokens: int,
    max_spec_k: int,
    scheduler_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from apps.spec_paged_scheduler import SpecPagedScheduler

    extra = dict(scheduler_kwargs or {})
    if mode == "baseline":
        sched = SpecPagedScheduler(runtime, draft_model=None, **extra)
    elif mode == "fixed_spec":
        sched = SpecPagedScheduler(
            runtime,
            draft_model=draft_model,
            num_speculative_tokens=min(4, max_spec_k),
            adaptive_policy=False,
            **extra,
        )
    else:
        sched = SpecPagedScheduler(
            runtime,
            draft_model=draft_model,
            num_speculative_tokens=max_spec_k,
            adaptive_policy=True,
            enable_ngram=True,
            fallback_on_draft_error=True,
            **extra,
        )

    per_workload: dict[str, Any] = {}
    all_tps: list[float] = []
    all_tpot_ms: list[float] = []
    outputs: dict[str, str] = {}

    try:
        # Warmup one short request to trigger CUDA kernels/allocators
        w_req = sched.submit(
            [{"role": "user", "content": "warmup"}],
            max_new_tokens=4,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
        )
        w_req.future.result(timeout=120)

        for name, prompt in WORKLOADS:
            t0 = time.perf_counter()
            req = sched.submit(
                [{"role": "user", "content": prompt}],
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
            )
            result = req.future.result(timeout=120)
            elapsed = max(1e-6, time.perf_counter() - t0)
            text = result.text
            tokens = max(1, len(runtime.tokenizer.encode(text)))
            tps = tokens / elapsed
            tpot_ms = (elapsed / tokens) * 1000.0
            all_tps.append(tps)
            all_tpot_ms.append(tpot_ms)
            outputs[name] = text
            per_workload[name] = {
                "tokens": tokens,
                "elapsed_s": round(elapsed, 4),
                "tps": round(tps, 2),
                "tpot_ms": round(tpot_ms, 3),
            }
    finally:
        stats_dict = sched.stats.to_dict()
        sched.stop()

    return {
        "mode": mode,
        "mean_tps": round(statistics.mean(all_tps), 2),
        "max_tps": round(max(all_tps), 2),
        "p50_tpot_ms": round(_percentile(all_tpot_ms, 50), 3),
        "p95_tpot_ms": round(_percentile(all_tpot_ms, 95), 3),
        "p99_tpot_ms": round(_percentile(all_tpot_ms, 99), 3),
        "spec_stats": stats_dict,
        "workloads": per_workload,
        "_outputs": outputs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="A2 GPU 生产级 300 TPS 基准与验收脚本")
    parser.add_argument("--model", default=None, help="目标模型路径")
    parser.add_argument("--draft-model", default=None, help="草稿模型路径（1B-Q4 推荐）")
    parser.add_argument("--synthetic-cuda", action="store_true", help="使用 CUDA 合成 fp16 模型运行全链路基准")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-spec-k", type=int, default=8)
    parser.add_argument("--target-tps", type=float, default=300.0)
    parser.add_argument("--out", type=str, default="docs/results/a2_300tps_production.json")
    args = parser.parse_args()

    sched_kwargs: dict[str, Any] = {}
    if args.synthetic_cuda:
        runtime, draft = _build_synthetic_cuda_runtime("cuda")
        sched_kwargs = {
            "block_size": 16,
            "prefill_chunk_tokens": 128,
            "kv_cache_dtype": "fp16",
            "num_gpu_blocks": 64,
            "prefix_cache_blocks": 0,
            "max_queue_size": 8,
            "enable_cpu_offload": False,
            "max_cpu_offload_mb": 16,
        }
    else:
        if not args.model or not args.draft_model:
            parser.error("需要提供 --model 和 --draft-model，或使用 --synthetic-cuda")
        from apps.runtime import InferenceRuntime
        from deepinfer.model_executor.models.qwen2 import Qwen2ForCausalLM

        runtime = InferenceRuntime(args.model)
        draft = Qwen2ForCausalLM.from_pretrained(args.draft_model).eval()

    base = run_mode(
        runtime, None, "baseline",
        max_new_tokens=args.max_new_tokens, max_spec_k=args.max_spec_k,
        scheduler_kwargs=sched_kwargs,
    )
    fixed = run_mode(
        runtime, draft, "fixed_spec",
        max_new_tokens=args.max_new_tokens, max_spec_k=args.max_spec_k,
        scheduler_kwargs=sched_kwargs,
    )
    prod = run_mode(
        runtime, draft, "prod_300tps",
        max_new_tokens=args.max_new_tokens, max_spec_k=args.max_spec_k,
        scheduler_kwargs=sched_kwargs,
    )

    parity_ok = all(base["_outputs"][k] == prod["_outputs"][k] for k in base["_outputs"])
    for r in (base, fixed, prod):
        r.pop("_outputs", None)

    summary = {
        "target_tps": args.target_tps,
        "parity_exact": parity_ok,
        "passed_target": prod["mean_tps"] >= args.target_tps and parity_ok,
        "speedup_vs_baseline": round(prod["mean_tps"] / max(1e-6, base["mean_tps"]), 2),
        "speedup_vs_fixed": round(prod["mean_tps"] / max(1e-6, fixed["mean_tps"]), 2),
        "results": {"baseline": base, "fixed_spec": fixed, "prod_300tps": prod},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if (parity_ok if args.synthetic_cuda else summary["passed_target"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
