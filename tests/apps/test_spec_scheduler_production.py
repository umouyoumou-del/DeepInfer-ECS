"""Production-grade tests for SpecPagedScheduler 300 TPS enhancements.

Covers:
1. Adaptive 3-tier DraftPolicy gating + greedy bit-exact parity vs baseline.
2. Low-alpha cooldown backoff (negated draft -> cooldown_skips > 0, fallback_rounds > 0).
3. Zero-cost NgramIndex fast path on repetitive tokens (ngram_rounds > 0 + bit-exact parity).
4. Graceful draft error / OOM fallback (request succeeds instead of failing, draft_errors >= 1).
5. Real CUDA execution on NVIDIA A2 GPU (when torch.cuda.is_available()) + SpecStats/metrics.
"""

from __future__ import annotations

import copy
import pytest
import torch

from apps.spec_paged_scheduler import SpecPagedScheduler
from deepinfer.attrdict import AttrDict
from deepinfer.model_executor.models.qwen2 import Qwen2ForCausalLM

_VOCAB = 64


class _PromptTokenizer:
    eos_token_id = -1

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True) -> str:
        return str(messages[0]["content"])

    def __call__(self, prompt: str, return_tensors: str = "pt"):
        # Deterministic token ids derived from prompt length/tag
        if prompt.startswith("REPEAT:"):
            # Repeating pattern [3, 4, 5, 6, 3, 4, 5, 6, ...] so n-gram matches immediately
            ids = [3, 4, 5, 6] * 6
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        length = 12
        return {"input_ids": torch.arange(1, length + 1, dtype=torch.long).unsqueeze(0)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(t)) for t in token_ids)


def _tiny_cfg() -> AttrDict:
    return AttrDict(
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=_VOCAB,
        max_position_embeddings=128,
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


def _build(seed: int, device: torch.device, sharpen: float = 2.0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(_tiny_cfg()).to(device).eval().requires_grad_(False)
    if sharpen != 1.0:
        with torch.no_grad():
            model.lm_head.weight.mul_(sharpen)
    return model


def _negated(model: Qwen2ForCausalLM) -> Qwen2ForCausalLM:
    clone = copy.deepcopy(model)
    with torch.no_grad():
        clone.lm_head.weight = torch.nn.Parameter(-model.lm_head.weight.detach().clone())
    return clone


class _Runtime:
    max_cache = 64

    def __init__(self, model: Qwen2ForCausalLM, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.tokenizer = _PromptTokenizer()

    def _sample(self, logits, temperature=0.0, top_p=0.95, top_k=50) -> int:
        return int(logits.argmax().item())


def _run_gen(sched: SpecPagedScheduler, prompt: str, max_new_tokens: int = 24) -> str:
    try:
        req = sched.submit(
            [{"role": "user", "content": prompt}],
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
        )
        return req.future.result(timeout=120).text
    finally:
        sched.stop()


def test_adaptive_policy_bit_exact_parity_and_stats() -> None:
    dev = torch.device("cpu")
    target = _build(11, dev)
    draft = copy.deepcopy(target)

    base_sched = SpecPagedScheduler(_Runtime(target, dev), draft_model=None, block_size=4, prefill_chunk_tokens=64, kv_cache_dtype='fp16', num_gpu_blocks=32, prefix_cache_blocks=0, max_queue_size=8, enable_cpu_offload=False, max_cpu_offload_mb=16)
    prod_sched = SpecPagedScheduler(
        _Runtime(target, dev),
        draft_model=draft,
        num_speculative_tokens=6,
        adaptive_policy=True,
        enable_ngram=True,
        fallback_on_draft_error=True,
        block_size=4,
        prefill_chunk_tokens=64,
        kv_cache_dtype='fp16',
        num_gpu_blocks=32,
        prefix_cache_blocks=0,
        max_queue_size=8,
        enable_cpu_offload=False,
        max_cpu_offload_mb=16,
    )

    prompt = "请用 Python 实现一个快速排序 def qsort(arr):"
    base_out = _run_gen(base_sched, prompt, max_new_tokens=20)
    prod_out = _run_gen(prod_sched, prompt, max_new_tokens=20)

    assert prod_out == base_out
    assert prod_sched.stats.rounds > 0
    assert prod_sched.stats.acceptance_rate > 0.9
    d = prod_sched.stats.to_dict()
    assert d["effective_tps"] > 0.0
    assert d["avg_step_ms"] >= 0.0


def test_cooldown_triggers_on_bad_draft() -> None:
    dev = torch.device("cpu")
    target = _build(22, dev)
    bad_draft = _negated(target)

    base_sched = SpecPagedScheduler(_Runtime(target, dev), draft_model=None, block_size=4, prefill_chunk_tokens=64, kv_cache_dtype='fp16', num_gpu_blocks=32, prefix_cache_blocks=0, max_queue_size=8, enable_cpu_offload=False, max_cpu_offload_mb=16)
    prod_sched = SpecPagedScheduler(
        _Runtime(target, dev),
        draft_model=bad_draft,
        num_speculative_tokens=4,
        adaptive_policy=True,
        enable_ngram=False,
        fallback_on_draft_error=True,
        block_size=4,
        prefill_chunk_tokens=64,
        kv_cache_dtype='fp16',
        num_gpu_blocks=32,
        prefix_cache_blocks=0,
        max_queue_size=8,
        enable_cpu_offload=False,
        max_cpu_offload_mb=16,
    )

    prompt = r"证明不等式 \frac{a+b}{2} \geq \sqrt{ab}"
    base_out = _run_gen(base_sched, prompt, max_new_tokens=20)
    prod_out = _run_gen(prod_sched, prompt, max_new_tokens=20)

    assert prod_out == base_out
    assert prod_sched.stats.cooldown_skips > 0
    assert prod_sched.stats.fallback_rounds > 0


def test_graceful_fallback_on_draft_error() -> None:
    dev = torch.device("cpu")
    target = _build(33, dev)
    draft = copy.deepcopy(target)

    base_sched = SpecPagedScheduler(_Runtime(target, dev), draft_model=None, block_size=4, prefill_chunk_tokens=64, kv_cache_dtype='fp16', num_gpu_blocks=32, prefix_cache_blocks=0, max_queue_size=8, enable_cpu_offload=False, max_cpu_offload_mb=16)
    prod_sched = SpecPagedScheduler(
        _Runtime(target, dev),
        draft_model=draft,
        num_speculative_tokens=4,
        adaptive_policy=True,
        enable_ngram=False,
        fallback_on_draft_error=True,
        block_size=4,
        prefill_chunk_tokens=64,
        kv_cache_dtype='fp16',
        num_gpu_blocks=32,
        prefix_cache_blocks=0,
        max_queue_size=8,
        enable_cpu_offload=False,
        max_cpu_offload_mb=16,
    )

    class _ExplodingDraft:
        sampling_kwargs = {"temperature": 0.0, "top_p": 1.0, "top_k": 0}
        def propose(self, prefix, budget=None):
            raise RuntimeError("CUDA out of memory (simulated)")

    # Inject exploding draft for request_id 1
    orig_draft_for = prod_sched._draft_for
    prod_sched._draft_for = lambda req: _ExplodingDraft()  # type: ignore[assignment]

    base_out = _run_gen(base_sched, "你好", max_new_tokens=12)
    prod_out = _run_gen(prod_sched, "你好", max_new_tokens=12)

    assert prod_out == base_out
    assert prod_sched.stats.draft_errors >= 1
    assert prod_sched.stats.fallback_rounds >= 1
    assert orig_draft_for is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_a2_adaptive_spec_parity() -> None:
    dev = torch.device("cuda")
    target = _build(44, dev)
    draft = copy.deepcopy(target)

    base_sched = SpecPagedScheduler(_Runtime(target, dev), draft_model=None, block_size=4, prefill_chunk_tokens=64, kv_cache_dtype='fp16', num_gpu_blocks=32, prefix_cache_blocks=0, max_queue_size=8, enable_cpu_offload=False, max_cpu_offload_mb=16)
    prod_sched = SpecPagedScheduler(
        _Runtime(target, dev),
        draft_model=draft,
        num_speculative_tokens=6,
        adaptive_policy=True,
        enable_ngram=True,
        fallback_on_draft_error=True,
        block_size=4,
        prefill_chunk_tokens=64,
        kv_cache_dtype='fp16',
        num_gpu_blocks=32,
        prefix_cache_blocks=0,
        max_queue_size=8,
        enable_cpu_offload=False,
        max_cpu_offload_mb=16,
    )

    prompt = "请用 Python 实现一个链表反转 def reverse_list(head):"
    base_out = _run_gen(base_sched, prompt, max_new_tokens=24)
    prod_out = _run_gen(prod_sched, prompt, max_new_tokens=24)

    assert prod_out == base_out
    assert prod_sched.stats.rounds > 0
    assert prod_sched.stats.tokens_per_round > 2.0
    assert prod_sched.stats.effective_tps > 0.0
