"""GGUF -> DeepInfer native Qwen3.5 runtime (no llama.cpp, no conversion step)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch

from deepinfer.logger import init_logger

from .config import Qwen35Config
from .model import Qwen35Cache, Qwen35Model

logger = init_logger(__name__)

_LAYER_FULL = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
               "attn_q_norm.weight", "attn_k_norm.weight")
_LAYER_LINEAR = ("attn_qkv.weight", "attn_gate.weight", "ssm_conv1d.weight", "ssm_dt.bias",
                 "ssm_a", "ssm_alpha.weight", "ssm_beta.weight", "ssm_norm.weight", "ssm_out.weight")
_LAYER_COMMON = ("attn_norm.weight", "post_attention_norm.weight",
                 "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")


def is_qwen35_gguf(path: str | Path) -> bool:
    """Cheap check of ``general.architecture`` without loading any tensor."""
    from deepinfer.moe.gguf_index import GGUFIndex

    with GGUFIndex(path) as index:
        return str(index.metadata.get("general.architecture", "")) == "qwen35"


def _torch_dtype(name: str | None, device: torch.device) -> torch.dtype:
    if name in (None, "auto"):
        return torch.float16 if device.type == "cuda" else torch.bfloat16
    table = {"float16": torch.float16, "fp16": torch.float16, "half": torch.float16,
             "bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float32": torch.float32, "fp32": torch.float32}
    if name not in table:
        raise ValueError(f"unsupported dtype {name!r}")
    return table[name]


class Qwen35GGUFRuntime:
    """A Qwen3.5 checkpoint that runs on the DeepInfer model path."""

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        meta_dir: str | Path | None = None,
        device: str = "auto",
        dtype: str | None = None,
        max_seq: int = 8192,
        verbose: bool = True,
        tokenizer_path: str | Path | None = None,
        gpu_layers: int | str = "auto",
        quant: str = "auto",
    ) -> None:
        from deepinfer.moe.gguf_index import GGUFIndex

        self.path = Path(gguf_path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = _torch_dtype(dtype, self.device)
        self.verbose = verbose
        self.max_seq = int(max_seq)
        self.quant = quant
        self.meta_dir = Path(meta_dir) if meta_dir else self._guess_meta_dir()

        t0 = time.time()
        with GGUFIndex(self.path) as index:
            meta = dict(index.metadata)
            self.cfg = Qwen35Config.from_gguf_metadata(meta)
            self._meta = meta
            self.layer_device, self.head_device = self._plan_devices(index, gpu_layers)
            self.weights = self._load_weights(index)
        self.model = Qwen35Model(self.cfg, self.weights, self.device, self.dtype,
                                 layer_device=self.layer_device, head_device=self.head_device,
                                 layer_dtype=getattr(self, "layer_dtype", None))
        self.cache = Qwen35Cache(self.cfg, self.device, devices=self.layer_device)
        self.tokenizer = self._load_tokenizer(tokenizer_path)
        self.chat_template_kwargs: dict[str, Any] = {"enable_thinking": False}
        self.load_seconds = time.time() - t0
        if verbose:
            logger.info("%s", self.cfg.describe())
            logger.info(
                "loaded %s: %.2f GiB on %s (%s) in %.1fs",
                self.path.name,
                self.model.weight_bytes() / 2**30,
                self.device,
                str(self.dtype).replace("torch.", ""),
                self.load_seconds,
            )

    # ------------------------------------------------------------------ load
    #: 2-D weights worth keeping in int4: big matmuls only, never norms or convs
    _QUANT_SUFFIXES = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                       "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
                       "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "output.weight")

    def _quantize(self, name: str, array):
        """Pack a host-side weight into DeepInfer's SM86 W4A16 layout.

        The packing runs on the CPU on purpose: ``W4A16Linear.load_from_linear``
        quantizes float32 tensors on whatever device they live on, and a 248k x
        4096 head would need ~4 GiB of GPU scratch for that.
        """
        from deepinfer.model_executor.models.qwen2_w4a16 import W4A16Linear
        from deepinfer.quantization.pack import pack_symmetric_int4

        out_features, in_features = int(array.shape[0]), int(array.shape[1])
        if in_features % 128 or out_features % 8:
            return None
        weight = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
        module = W4A16Linear(in_features, out_features, False, group_size=128,
                             device=self.device, dtype=torch.float16)
        packed, scales = pack_symmetric_int4(weight, group_size=128)
        module.load_from_packed(packed, scales)
        del weight, packed, scales
        return module

    def _quant_enabled(self) -> bool:
        if self.quant in ("none", "off", "false"):
            return False
        if self.device.type != "cuda":
            return False
        try:
            import cupy  # noqa: F401
        except Exception:
            if self.verbose:
                logger.warning("CuPy missing - falling back to fp16 weights")
            return False
        return True

    def _guess_meta_dir(self) -> Path | None:
        for cand in (self.path.parent, self.path.parent.parent / "meta", self.path.parent / "meta"):
            if cand.is_dir() and (cand / "tokenizer.json").exists():
                return cand
        return None

    def _plan_devices(self, index, gpu_layers: int | str):
        """Decide which layers live on the GPU.

        ``gpu_layers`` may be an int (0 = CPU only) or ``"auto"``: the first N
        layers go to ``self.device`` until the free VRAM budget is used up
        (embedding + KV + 8 % headroom are reserved)."
        """
        cfg = self.cfg
        cpu = torch.device("cpu")
        if self.device.type != "cuda":
            return [cpu] * cfg.n_layers, cpu
        if isinstance(gpu_layers, str) and gpu_layers.lower() in ("all", "gpu", "-1"):
            return [self.device] * cfg.n_layers, self.device
        if isinstance(gpu_layers, int):
            n_gpu = max(0, min(cfg.n_layers, gpu_layers))
        else:
            free = torch.cuda.mem_get_info(self.device)[0]
            budget = int(free * 0.88) - (768 << 20)
            embed_bytes = index.tensor("token_embd.weight").element_count * (
                2 if self.dtype in (torch.float16, torch.bfloat16) else 4)
            reserve = embed_bytes + self._kv_bytes_estimate()
            itemsize = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
            per_layer = []
            for layer in range(cfg.n_layers):
                total = 0
                for name in index.tensor_names(f"blk.{layer}."):
                    total += index.tensor(name).element_count
                # int4 W4A16 keeps ~1/4 of the fp16 footprint plus 16-bit scales
                factor = 0.35 if self._quant_enabled() else 1.0
                per_layer.append(int(total * itemsize * factor))
            n_gpu = 0
            used = reserve
            for layer in range(cfg.n_layers):
                if used + per_layer[layer] > budget:
                    break
                used += per_layer[layer]
                n_gpu += 1
            if self.verbose:
                logger.info("vram budget %.2f GiB: %d/%d layers on %s, rest on CPU",
                            budget / 2**30, n_gpu, cfg.n_layers, self.device)
        devices = [self.device if i < n_gpu else cpu for i in range(cfg.n_layers)]
        head = self.device if n_gpu > 0 else cpu
        return devices, head

    def _kv_bytes_estimate(self) -> int:
        cfg = self.cfg
        per_token = 2 * cfg.n_kv_heads * cfg.head_dim * 2
        full = sum(1 for i in range(cfg.n_layers) if cfg.is_full_attention(i))
        delta = (cfg.n_layers - full) * cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state * 4
        return full * self.max_seq * per_token + delta

    def _load_weights(self, index) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        names = set(index.tensor_names())
        out: dict[str, torch.Tensor] = {}

        from deepinfer.moe.gguf_index import dequantize

        def fetch(name: str, *, transpose: bool = False, device=None) -> torch.Tensor:
            """Dequantize straight into the target device, one row block at a time.

            ``read_tensor`` materialises the whole tensor as float32 in host RAM
            first, which is 2x the fp16 size and 4x the Q4 size - enough to OOM a
            16 GiB box on the 248k x 4096 embedding.
            """
            target = self.device if device is None else device
            info = index.tensor(name)
            if not info.is_quantized:
                array = index.read_tensor(name)
                if transpose:
                    array = array.T
                want = np.float16 if self.dtype == torch.float16 else (
                    np.float32 if self.dtype == torch.float32 else array.dtype)
                # cast on the host: `.to(cuda, dtype)` would first build a full
                # float32 copy on the GPU (4 GiB for the 248k x 4096 embedding)
                host = np.ascontiguousarray(array, dtype=want)
                del array
                tensor = torch.from_numpy(host).to(target)
                del host
                return tensor
            raw = index.read_raw(info)
            byte_row = int(np.prod(info.byte_shape[1:])) if len(info.byte_shape) > 1 else 0
            rows = int(info.byte_shape[0])
            out = torch.empty(info.numpy_shape, dtype=self.dtype, device=target)
            if transpose:
                out = out.t().contiguous()
            budget = 192 << 20                       # dequantize <= 192 MiB per step
            step = max(1, min(rows, budget // max(byte_row, 1)))
            for start in range(0, rows, step):
                end = min(rows, start + step)
                block = raw[start * byte_row:end * byte_row].reshape((end - start,) + tuple(info.byte_shape[1:]))
                arr = dequantize(block, info.qtype)
                piece = torch.from_numpy(np.ascontiguousarray(arr)).to(target, dtype=self.dtype)
                if transpose:
                    out[:, start:end] = piece.t()
                else:
                    out[start:end] = piece
                del arr, piece
            return out

        # CPU layers stay in float32: PyTorch has no fast fp16 CPU GEMM, and a
        # handful of offloaded layers otherwise dominates decode time.
        want_quant = self._quant_enabled()
        cpu_dtype = torch.float32 if self.dtype != torch.float32 else self.dtype
        self.layer_dtype = [cpu_dtype if self.layer_device[i].type == "cpu" else self.dtype
                            for i in range(self.cfg.n_layers)]
        out["token_embd.weight"] = fetch("token_embd.weight")
        out["output_norm.weight"] = fetch("output_norm.weight", device=self.head_device)
        if "output.weight" in names:
            module = self._quantize("output.weight", index.read_tensor("output.weight")) if want_quant else None
            out["output.weight"] = module if module is not None else fetch(
                "output.weight", device=self.head_device)
            torch.cuda.empty_cache()

        for layer in range(cfg.n_layers):
            prefix = f"blk.{layer}."
            wanted = list(_LAYER_COMMON) + list(_LAYER_FULL if cfg.is_full_attention(layer) else _LAYER_LINEAR)
            for suffix in wanted:
                name = prefix + suffix
                if name not in names:
                    raise KeyError(f"{self.path.name} is missing tensor {name!r}")
                layer_dev = self.layer_device[layer]
                saved = self.dtype
                self.dtype = self.layer_dtype[layer]
                try:
                    if suffix == "ssm_conv1d.weight":
                        out[name] = fetch(name, transpose=True, device=layer_dev)
                    elif want_quant and suffix in self._QUANT_SUFFIXES:
                        module = self._quantize(name, index.read_tensor(name))
                        if module is None:
                            out[name] = fetch(name, device=layer_dev)
                        else:
                            out[name] = module
                            torch.cuda.empty_cache()
                    else:
                        out[name] = fetch(name, device=layer_dev)
                finally:
                    self.dtype = saved
        return out

    def _load_tokenizer(self, tokenizer_path: str | Path | None):
        try:
            from tokenizers import Tokenizer
        except Exception:  # pragma: no cover
            return None
        candidates = []
        if tokenizer_path:
            candidates.append(Path(tokenizer_path))
        if self.meta_dir:
            candidates.append(Path(self.meta_dir) / "tokenizer.json")
        for path in candidates:
            if path.is_file():
                tok = Tokenizer.from_file(str(path))
                meta = {}
                cfg_file = (Path(self.meta_dir) / "tokenizer_config.json") if self.meta_dir else None
                if cfg_file and cfg_file.is_file():
                    meta = json.loads(cfg_file.read_text(encoding="utf-8"))
                template = meta.get("chat_template")
                if isinstance(template, list):  # some repos store named templates
                    template = template[0].get("template") if template else None
                if template:
                    tok.chat_template = template
                self._chat_template = template
                return tok
        return None

    # ------------------------------------------------------------- tokenize
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("no tokenizer.json found; pass tokenizer_path=")
        return list(self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        if self.tokenizer is None:
            raise RuntimeError("no tokenizer.json found; pass tokenizer_path=")
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def render_chat(self, messages: Sequence[dict], *, add_generation_prompt: bool = True) -> str:
        """Render the repo's Jinja chat template (Qwen3.5 style) without transformers."""
        template = getattr(self, "_chat_template", None)
        if template:
            try:
                from jinja2 import Template as JinjaTemplate

                context = {
                    "messages": [dict(m) for m in messages],
                    "add_generation_prompt": add_generation_prompt,
                    "tools": None,
                    "bos_token": "",
                    "eos_token": "",
                    **self.chat_template_kwargs,
                }
                return JinjaTemplate(template).render(**context)
            except Exception as exc:  # pragma: no cover - template quirks
                logger.warning("chat template render failed (%s); falling back to plain text", exc)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def chat_ids(self, messages: Sequence[dict], *, add_generation_prompt: bool = True) -> list[int]:
        return self.encode(self.render_chat(messages, add_generation_prompt=add_generation_prompt))

    # -------------------------------------------------------------- sampling
    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> int:
        logits = logits.float()
        if temperature <= 0:
            return int(torch.argmax(logits).item())
        logits = logits / temperature
        if top_k and top_k > 0:
            k = min(top_k, logits.shape[-1])
            values, indices = torch.topk(logits, k)
            logits = torch.full_like(logits, float("-inf")).scatter(0, indices, values)
        probs = torch.softmax(logits, dim=-1)
        if top_p and 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            mask = cumulative - sorted_probs > top_p
            sorted_probs[mask] = 0.0
            probs = torch.zeros_like(probs).scatter(0, sorted_idx, sorted_probs)
            probs = probs / probs.sum()
        return int(torch.multinomial(probs, 1).item())

    # ------------------------------------------------------------- generate
    @torch.no_grad()
    def generate_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.95,
        stop_ids: Sequence[int] | None = None,
        on_token=None,
        reset_cache: bool = True,
    ) -> list[int]:
        if reset_cache:
            self.cache.reset()
        stop = set(int(t) for t in (stop_ids or []))
        ids = torch.tensor(list(prompt_ids), dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            raise ValueError("empty prompt")
        if ids.numel() > self.max_seq:
            raise ValueError(f"prompt of {ids.numel()} tokens exceeds max_seq={self.max_seq}")

        t0 = time.time()
        logits = self.model.forward(ids, self.cache, start_pos=0)[-1]
        self.cache.length = int(ids.numel())
        prefill_s = time.time() - t0
        out: list[int] = []
        pos = self.cache.length
        for step in range(max_new_tokens):
            nxt = self._sample(logits, temperature, top_k, top_p)
            out.append(nxt)
            if on_token is not None:
                on_token(nxt)
            if nxt in stop or pos >= self.max_seq:
                break
            logits = self.model.forward(
                torch.tensor([nxt], dtype=torch.long, device=self.device), self.cache, start_pos=pos
            )[-1]
            pos += 1
        if self.verbose and out:
            decode_s = time.time() - t0 - prefill_s
            logger.info("prefill %d tok in %.2fs, decode %d tok at %.2f tok/s",
                        ids.numel(), prefill_s, len(out), len(out) / max(decode_s, 1e-6))
        return out

    def generate_text(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.95,
        stop_ids: Sequence[int] | None = None,
    ) -> str:
        ids = self.encode(prompt)
        new = self.generate_ids(ids, max_new_tokens=max_new_tokens, temperature=temperature,
                                top_k=top_k, top_p=top_p, stop_ids=stop_ids)
        return self.decode(new)

    def chat(self, messages: Sequence[dict], **kwargs: Any) -> str:
        ids = self.chat_ids(messages)
        new = self.generate_ids(ids, **kwargs)
        return self.decode(new)

    # ------------------------------------------------------------------ bench
    @torch.no_grad()
    def bench(self, steps: int = 8) -> dict:
        """Per-token timing split into embedding / layers / head."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ids = torch.tensor([self.encode("Hello")[0]], dtype=torch.long, device=self.device)
        self.cache.reset()
        self.model.forward(ids, self.cache, 0)
        torch.cuda.synchronize()

        t_embed = t_layer = t_head = 0.0
        pos = 1
        for _ in range(steps):
            t0 = time.perf_counter()
            x = torch.nn.functional.embedding(ids, self.weights["token_embd.weight"])
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            # reuse the model's own layer loop by calling forward on a 1-token step
            self.model.forward(ids, self.cache, pos)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            t_embed += t1 - t0
            t_layer += t2 - t1
            pos += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        trace: list = []
        t0 = time.perf_counter()
        self.model.forward(ids, self.cache, pos, trace=trace)
        torch.cuda.synchronize()
        traced_ms = (time.perf_counter() - t0) * 1000
        n = max(1, steps)
        return {
            "traced_step_ms": round(traced_ms, 2),
            "layers_ms": trace,
            "ms_per_token": round((t_embed + t_layer) / n * 1000, 2),
            "ms_embed": round(t_embed / n * 1000, 2),
            "ms_forward": round(t_layer / n * 1000, 2),
            "tok_s": round(n / max(t_embed + t_layer, 1e-9), 2),
            "quant": self.quant,
            "layers_gpu": sum(1 for d in self.layer_device if d.type == "cuda"),
        }

    @torch.no_grad()
    def profile_step(self, steps: int = 3) -> str:
        """Top CUDA kernels of the decode step (PyTorch profiler table)."""
        ids = torch.tensor([self.encode("Hello")[0]], dtype=torch.long, device=self.device)
        self.cache.reset()
        self.model.forward(ids, self.cache, 0)
        torch.cuda.synchronize()
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            pos = 1
            for _ in range(steps):
                self.model.forward(ids, self.cache, pos)
                pos += 1
            torch.cuda.synchronize()
        return prof.key_averages().table(sort_by="cuda_time_total", row_limit=18)

    # -------------------------------------------------------------- helpers
    def eos_ids(self) -> list[int]:
        """End-of-turn ids: the GGUF eos plus the chat template's own end tokens."""
        meta = self._meta
        ids: list[int] = []
        for key in ("tokenizer.ggml.eos_token_id",):
            value = meta.get(key)
            if isinstance(value, (int, float)):
                ids.append(int(value))
        for piece in ("<|im_end|>", "<|endoftext|>"):
            try:
                enc = self.encode(piece)
            except Exception:
                continue
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        return ids
