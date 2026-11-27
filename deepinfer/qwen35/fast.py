"""Fast Qwen3.5 GGUF runtime for SM86 (DeepInfer-ECS native path, no llama.cpp).

* weights stay in their GGUF quantization (Q4_K / Q6_K / IQ4_XS / Q8_0),
  re-laid-out losslessly for the dp4a GEMV (see ``kernels.py``); activations go
  int8 per 32 values, as in llama.cpp's CUDA backend;
* one decode step = ~280 kernels for the 9B (fused delta-net / attention / GEMV)
  captured in a single CUDA graph, including the sampler, so the host only
  replays it and reads back token ids;
* prefill runs in chunks: weights are dequantized to fp16 (a bounded number of
  rows at a time) and multiplied with cuBLAS; the delta-net recurrence runs in a
  sequential kernel, attention uses PyTorch SDPA over the fp16 KV cache.

Shapes come from the GGUF (Qwen3.5-9B, Qwen3.8-27B, ...).  When the weights
leave too little VRAM, the token embedding (one row read per token) stays in
page-locked host memory that the kernels read over PCIe.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from deepinfer.logger import init_logger

from . import kernels as K
from . import ops
from .config import Qwen35Config

logger = init_logger(__name__)

ATT_CHUNK = 32      # minimum keys per attention split
ATT_SPLITS = 24     # attention splits per kv head (key range per split follows the context)
DQ_FULL = 56 << 20      # prefill dequantizes a whole matrix to fp16 up to this many weights (9B: 50M) ...
DQ_ELEMS = 32 << 20     # ... larger ones (27B FFN: 89M) go in row chunks through a buffer of this size
VRAM_RESERVE = 400 << 20    # left free after loading: prefill activations, cuBLAS, allocator slack
STAGE_BYTES = 64 << 20      # raw GGUF rows go through this device buffer while loading (no transient copies)


@dataclass
class SamplingParams:
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    seed: int = -1


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    finish_reason: str = "length"

    @property
    def prefill_tps(self) -> float:
        return self.prompt_tokens / self.prefill_s if self.prefill_s > 0 else 0.0

    @property
    def decode_tps(self) -> float:
        return self.completion_tokens / self.decode_s if self.decode_s > 0 else 0.0


@dataclass
class _Layer:
    idx: int
    full: bool
    attn_norm: torch.Tensor
    post_norm: torch.Tensor
    gate: K.QTensor
    up: K.QTensor
    down: K.QTensor
    mats: dict = field(default_factory=dict)       # name -> QTensor
    vecs: dict = field(default_factory=dict)       # name -> fp32 tensor


class FastQwen35:
    """Qwen3.5 (arch ``qwen35``) GGUF on one SM86 GPU."""

    def __init__(self, gguf_path: str | Path, *, max_ctx: int = 8192, device: str = "cuda:0",
                 prefill_chunk: int = 4096, verbose: bool = True, graphs: bool = True,
                 draft_vocab: str | Path | np.ndarray | None = "auto", embed_on_host: bool | None = None,
                 kv_cache: str = "auto") -> None:
        from deepinfer.moe.gguf_index import GGUFIndex

        self.path = Path(gguf_path)
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.max_ctx = int(max_ctx)
        self.prefill_chunk = int(prefill_chunk)
        self.verbose = verbose
        self.use_graphs = graphs
        t0 = time.time()
        with GGUFIndex(self.path) as index:
            self.meta = dict(index.metadata)
            self.cfg = Qwen35Config.from_gguf_metadata(self.meta)
            self._check_config()
            c = self.cfg
            self.D, self.FF = c.hidden_size, c.intermediate_size
            self.gdn = ops.GdnShape(nk=c.ssm_groups, nv=c.ssm_dt_rank)
            self.att = ops.AttnShape(nq=c.n_heads, nkv=c.n_kv_heads)
            self.slots = ops.Slots()
            self.embed_on_host, self.kv_q8 = self._plan_memory(index, embed_on_host, kv_cache)
            self._stage = torch.empty(STAGE_BYTES, dtype=torch.uint8, device=self.device)
            self._arena = K.Arena(self._arena_bytes(index), self.device)
            self._load(index)
            del self._stage
            torch.cuda.empty_cache()
            self._alloc()
            self._load_draft_head(index, draft_vocab)
        self._alloc_mtp()
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.load_s = time.time() - t0
        if verbose:
            logger.info("%s", self.cfg.describe())
            logger.info("fast qwen35: %.2f GiB weights on %s%s in %.1fs, ctx %d (%s KV), %.0f MiB VRAM free",
                        self.weight_bytes() / 2**30, self.device,
                        f" + {self.embd_bytes / 2**20:.0f} MiB embedding in host memory" if self.embed_on_host else "",
                        self.load_s, self.max_ctx, "int8" if self.kv_q8 else "fp16",
                        torch.cuda.mem_get_info(self.device)[0] / 2**20)

    # ------------------------------------------------------------------ load
    def _check_config(self) -> None:
        c = self.cfg
        bad = {}
        if c.hidden_size % 1024 or c.hidden_size > 8192:
            bad["hidden_size"] = c.hidden_size
        if c.intermediate_size % 1024:
            bad["intermediate_size"] = c.intermediate_size
        if c.head_dim != ops.HEAD_DIM_ATT or c.n_kv_heads < 1 or c.n_heads % c.n_kv_heads \
                or c.n_heads // c.n_kv_heads not in ops.ATT_GROUPS or (c.n_heads * 256) % 1024:
            bad["attention"] = (c.n_heads, c.n_kv_heads, c.head_dim)
        if c.ssm_state != ops.HEAD_DIM_V or c.conv_kernel != 4 or c.ssm_groups < 1 or c.ssm_dt_rank % c.ssm_groups \
                or c.ssm_dt_rank % 8 or c.ssm_inner != c.ssm_dt_rank * ops.HEAD_DIM_V:
            bad["delta-net"] = (c.ssm_groups, c.ssm_dt_rank, c.ssm_state, c.ssm_inner, c.conv_kernel)
        if c.rope_dim > c.head_dim or c.rope_dim % 2:
            bad["rope_dim"] = c.rope_dim
        if bad:
            raise NotImplementedError(f"fast path does not support these Qwen3.5 shapes: {bad}")

    def _plan_memory(self, index, embed_on_host: bool | None, kv_cache: str) -> tuple[bool, bool]:
        """Token embedding on the host and/or an int8 KV cache, in that order, until the weights, cache,
        recurrent state and a reserve fit in free VRAM (an explicit choice is kept as given)."""
        if kv_cache not in ("auto", "f16", "q8"):
            raise ValueError("kv_cache must be 'auto', 'f16' or 'q8'")
        c = self.cfg
        n_full = sum(1 for i in range(c.n_layers) if c.is_full_attention(i))
        n_lin = c.n_layers - n_full
        kv_layers = n_full + min(1, c.nextn_layers)
        state = n_lin * (self.slots.nss * self.gdn.nv * 128 * 128 * 4 + self.slots.nsc * 3 * self.gdn.conv_dim * 4)
        embd = index.tensor("token_embd.weight").nbytes
        fixed = self._arena_bytes(index) + state + VRAM_RESERVE
        free = torch.cuda.mem_get_info(self.device)[0]

        def fits(host: bool, q8: bool) -> bool:
            kv = kv_layers * (self.max_ctx + 8) * ops.KVCache.bytes_per_row(c.n_kv_heads, q8)
            return fixed + kv + (0 if host else embd) <= free

        hosts = [False, True] if embed_on_host is None else [bool(embed_on_host)]
        q8s = [False, True] if kv_cache == "auto" else [kv_cache == "q8"]
        for q8 in q8s:
            for host in hosts:
                if fits(host, q8):
                    return host, q8
        if self.verbose:
            logger.warning("the model may not fit: %.0f MiB free for %.0f MiB of weights, state and reserve",
                           free / 2**20, fixed / 2**20)
        return hosts[-1], q8s[-1]

    def _raw(self, index, name: str) -> torch.Tensor:
        info = index.tensor(name)
        view = index.read_raw(info)
        return torch.from_numpy(np.array(view, copy=True)).to(self.device)

    def _matrix_names(self, index) -> list[str]:
        c = self.cfg
        names = ["output.weight"]
        for i in range(c.n_layers + (1 if c.nextn_layers >= 1 else 0)):
            p = f"blk.{i}."
            if i == c.n_layers and p + "nextn.eh_proj.weight" not in index.tensors:
                break
            mats = ["ffn_gate", "ffn_up", "ffn_down"]
            if i == c.n_layers:
                mats += ["attn_q", "attn_k", "attn_v", "attn_output", "nextn.eh_proj"]
            elif c.is_full_attention(i):
                mats += ["attn_q", "attn_k", "attn_v", "attn_output"]
            else:
                mats += ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out"]
            names += [p + m + ".weight" for m in mats]
        return names

    def _arena_bytes(self, index) -> int:
        total = 0
        for name in self._matrix_names(index):
            info = index.tensor(name)
            total += K.QTensor.alloc_bytes(int(info.qtype), int(info.dims[1]), int(info.dims[0]))
        return total

    def _q(self, index, name: str) -> K.QTensor:
        """A quantized matrix, repacked on the GPU in row chunks that fit the staging buffer."""
        info = index.tensor(name)
        qt = K.QTensor.alloc(int(info.qtype), int(info.dims[1]), int(info.dims[0]), self.device, self._arena)
        qt.name = name
        raw = index.read_raw(info).reshape(-1)
        rb = qt.raw_row_bytes
        step = max(1, self._stage.numel() // rb)
        for r0 in range(0, qt.rows, step):
            nr = min(step, qt.rows - r0)
            self._stage[: nr * rb].copy_(torch.from_numpy(np.ascontiguousarray(raw[r0 * rb:(r0 + nr) * rb])))
            qt.repack(self._stage, r0, nr)
        torch.cuda.current_stream().synchronize()          # the stage is reused by the next copy
        return qt

    def _f32(self, index, name: str) -> torch.Tensor:
        arr = np.ascontiguousarray(index.read_tensor(name), dtype=np.float32)
        return torch.from_numpy(arr).to(self.device)

    def _load_embedding(self, index) -> None:
        info = index.tensor("token_embd.weight")
        if int(info.qtype) != K.GGML_Q4_K:
            raise NotImplementedError("token_embd must be Q4_K")
        self.vocab = int(info.dims[1])
        self.embd_bytes = int(info.nbytes)
        if not self.embed_on_host:
            self.embd = self._raw(index, "token_embd.weight")
            self.embd_ptr = K.ptr(self.embd)
            return
        import cupy as cp

        # page-locked + registered with the driver: kernels read the one row per token over PCIe
        # (the device can use the host pointer as is; checked: CanUseHostPointerForRegisteredMem)
        if not cp.cuda.Device(self.device.index or 0).attributes.get("CanUseHostPointerForRegisteredMem", 0):
            raise RuntimeError("device cannot read registered host memory through the host pointer")
        buf = np.empty(self.embd_bytes, dtype=np.uint8)
        buf[:] = index.read_raw(info).reshape(-1)
        cp.cuda.runtime.hostRegister(buf.ctypes.data, buf.nbytes,
                                     cp.cuda.runtime.hostAllocMapped | cp.cuda.runtime.hostAllocPortable)
        self._embd_host = buf
        self.embd = None
        self.embd_ptr = np.uint64(buf.ctypes.data)

    def _load(self, index) -> None:
        c = self.cfg
        self.head = self._q(index, "output.weight")
        self.layers: list[_Layer] = []
        for i in range(c.n_layers):
            p = f"blk.{i}."
            full = c.is_full_attention(i)
            layer = _Layer(i, full, self._f32(index, p + "attn_norm.weight"),
                           self._f32(index, p + "post_attention_norm.weight"),
                           self._q(index, p + "ffn_gate.weight"), self._q(index, p + "ffn_up.weight"),
                           self._q(index, p + "ffn_down.weight"))
            if full:
                for n in ("attn_q", "attn_k", "attn_v", "attn_output"):
                    layer.mats[n] = self._q(index, p + n + ".weight")
                for n in ("attn_q_norm", "attn_k_norm"):
                    layer.vecs[n] = self._f32(index, p + n + ".weight")
            else:
                for n in ("attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out"):
                    layer.mats[n] = self._q(index, p + n + ".weight")
                layer.vecs["conv"] = self._f32(index, p + "ssm_conv1d.weight").contiguous()   # [conv_dim, 4]
                layer.vecs["ssm_a"] = self._f32(index, p + "ssm_a")
                layer.vecs["dt_bias"] = self._f32(index, p + "ssm_dt.bias")
                layer.vecs["ssm_norm"] = self._f32(index, p + "ssm_norm.weight")
            self.layers.append(layer)
        self._load_embedding(index)
        self.out_norm = self._f32(index, "output_norm.weight")
        self.mtp = None
        if c.nextn_layers >= 1 and f"blk.{c.n_layers}.nextn.eh_proj.weight" in index.tensors:
            p = f"blk.{c.n_layers}."
            mtp = _Layer(c.n_layers, True, self._f32(index, p + "attn_norm.weight"),
                         self._f32(index, p + "post_attention_norm.weight"),
                         self._q(index, p + "ffn_gate.weight"), self._q(index, p + "ffn_up.weight"),
                         self._q(index, p + "ffn_down.weight"))
            for n in ("attn_q", "attn_k", "attn_v", "attn_output"):
                mtp.mats[n] = self._q(index, p + n + ".weight")
            mtp.mats["eh_proj"] = self._q(index, p + "nextn.eh_proj.weight")
            for n in ("attn_q_norm", "attn_k_norm"):
                mtp.vecs[n] = self._f32(index, p + n + ".weight")
            for n in ("enorm", "hnorm", "shared_head_norm"):
                mtp.vecs[n] = self._f32(index, p + "nextn." + n + ".weight")
            self.mtp = mtp
        torch.cuda.empty_cache()

    def _load_draft_head(self, index, draft_vocab) -> None:
        """The MTP draft only needs an argmax, so it may use a subset of the LM-head rows (the
        verification always uses the full head, so this changes speed, never the output).  The
        subset is a copy of those rows, so it is skipped when VRAM is short."""
        self.draft_head, self.draft_map = None, None
        if self.mtp is None or draft_vocab is None:
            return
        ids = None
        if isinstance(draft_vocab, np.ndarray):
            ids = draft_vocab
        elif draft_vocab == "auto":
            cand = self.path.with_suffix(".draft_vocab.npy")
            bundled = Path(__file__).with_name("qwen35_draft_vocab.npy")
            for f in (cand, bundled):
                if f.is_file():
                    ids = np.load(f)
                    break
        else:
            ids = np.load(draft_vocab)
        if ids is None and draft_vocab == "auto" and self.vocab == 248320:
            # Qwen3.5 tokenizer: generated text stays inside the byte-level BPE range (< 151643);
            # the extended multilingual block is skipped, the control tokens (<|im_end|>, ...) kept.
            ids = np.concatenate([np.arange(0, 151628), np.arange(248044, self.vocab)])
        if ids is None:
            return
        ids = np.unique(np.asarray(ids, dtype=np.int64))
        ids = ids[(ids >= 0) & (ids < self.vocab)]
        n = len(ids) - len(ids) % 16                    # GEMV rows must be a multiple of 16
        ids = ids[:n]
        if n < 1024 or n >= self.vocab:
            return
        need = self.head.nbytes * n // self.vocab
        free = torch.cuda.mem_get_info(self.device)[0]
        if draft_vocab == "auto" and need + VRAM_RESERVE > free:
            if self.verbose:
                logger.info("MTP draft head: full LM head (a %d-row copy needs %.0f MiB, %.0f MiB free)",
                            n, need / 2**20, free / 2**20)
            return
        info = index.tensor("output.weight")
        raw = index.read_raw(info).reshape(self.vocab, -1)
        sub = torch.from_numpy(np.ascontiguousarray(raw[ids])).to(self.device)
        self.draft_head = K.QTensor.from_raw(int(info.qtype), n, int(info.dims[0]), sub.reshape(-1))
        self.draft_head.name = "output.draft"
        del sub
        self.draft_map = torch.from_numpy(ids.astype(np.int32)).to(self.device)
        if self.verbose:
            logger.info("MTP draft head: %d of %d vocab rows (%.0f MiB)", n, self.vocab,
                        self.draft_head.nbytes / 2**20)

    def weight_bytes(self) -> int:
        """Weight bytes in VRAM (the embedding counts only when it is on the GPU)."""
        total = (0 if self.embed_on_host else self.embd_bytes) + self.head.nbytes + self.out_norm.numel() * 4
        for layer in self.layers + ([self.mtp] if self.mtp is not None else []):
            total += layer.gate.nbytes + layer.up.nbytes + layer.down.nbytes
            total += sum(m.nbytes for m in layer.mats.values())
            total += sum(v.numel() * 4 for v in layer.vecs.values()) + 2 * self.D * 4
        if self.draft_head is not None:
            total += self.draft_head.nbytes
        return total

    # ------------------------------------------------------------------ buffers
    def _act(self, K_: int) -> K.Act8:
        """A8 activation buffer of width ``K_`` (shared by all GEMVs of that input width)."""
        act = self._acts.get(K_)
        if act is None:
            act = self._acts[K_] = K.Act8(self.tmax, K_, self.device)
        return act

    def _alloc(self, tmax: int = 4) -> None:
        dev, c = self.device, self.cfg
        D, FF, gdn, att = self.D, self.FF, self.gdn, self.att
        self.tmax = tmax
        f32 = dict(dtype=torch.float32, device=dev)
        self.ids = torch.zeros(tmax, dtype=torch.int64, device=dev)
        self.ctl = torch.zeros(4, dtype=torch.int32, device=dev)      # [slot counter, pos, rng counter, log]
        self._acts: dict[int, K.Act8] = {}
        self.x = torch.zeros(tmax, D, **f32)
        self.a_hid = self._act(D)                       # trunk input of every projection
        self.a_ff = self._act(FF)                       # ffn_down input
        self.a_att = self._act(att.nq * ops.HEAD_DIM_ATT)        # attn_output input
        self.a_gdn = self._act(gdn.value_dim)           # ssm_out input
        self.qkv = torch.zeros(tmax, gdn.conv_dim, **f32)
        self.z = torch.zeros(tmax, gdn.value_dim, **f32)
        self.beta = torch.zeros(tmax, gdn.nv, **f32)
        self.alpha = torch.zeros(tmax, gdn.nv, **f32)
        self.qg = torch.zeros(tmax, att.nq * 2 * ops.HEAD_DIM_ATT, **f32)
        self.kr = torch.zeros(tmax, att.nkv * ops.HEAD_DIM_ATT, **f32)
        self.vr = torch.zeros(tmax, att.nkv * ops.HEAD_DIM_ATT, **f32)
        self.qrot = torch.zeros(tmax, att.nq, ops.HEAD_DIM_ATT, **f32)
        self.g = torch.zeros(tmax, FF, **f32)
        self.u = torch.zeros(tmax, FF, **f32)
        self.logits = torch.zeros(tmax, self.vocab, **f32)
        self.nsplit = ATT_SPLITS
        self.pm, self.pl, self.po = ops.attn_workspace(self.nsplit, dev, att)
        self.S = {}
        self.conv = {}
        self.kv: dict[int, ops.KVCache] = {}
        for layer in self.layers:
            if layer.full:
                self.kv[layer.idx] = ops.KVCache.alloc(self.max_ctx + 8, att.nkv, self.kv_q8, dev)
            else:
                self.S[layer.idx] = torch.zeros(self.slots.nss, gdn.nv, 128, 128, **f32)
                self.conv[layer.idx] = torch.zeros(self.slots.nsc, 3, gdn.conv_dim, **f32)
        if self.mtp is not None:
            self.kv[self.mtp.idx] = ops.KVCache.alloc(self.max_ctx + 8, att.nkv, self.kv_q8, dev)
        self.sampler = ops.Sampler(self.vocab, tmax, dev)
        self.samp = torch.zeros(tmax, dtype=torch.int64, device=dev)        # tokens sampled by a step
        self.ctl_m = torch.zeros(4, dtype=torch.int32, device=dev)          # MTP block: [-, pos, -, -]
        self.step_out = torch.zeros(4, dtype=torch.int64, device=dev)       # [n emitted, tok0, tok1, -]
        self.acc = torch.zeros(1, dtype=torch.int32, device=dev)
        self.out_log = torch.zeros(self.max_ctx + 16, dtype=torch.int64, device=dev)
        self.mtp_plans = None
        self.stats_steps = 0
        self.stats_accepted = 0
        self.plans: dict[int, list] = {}
        self.heads: dict[int, K.GemvPlan] = {}
        self.pos = 0                       # host mirror of ctl[1]
        self.slot = 0                      # host mirror of ctl[0]
        largest = max(qt.rows * qt.cols for layer in self.layers for qt in
                      [layer.gate, layer.up, layer.down, *layer.mats.values()])
        self._deq = torch.empty(largest if largest <= DQ_FULL else DQ_ELEMS, dtype=torch.float16, device=dev)

    def _alloc_mtp(self) -> None:
        if self.mtp is None:
            return
        dev, D = self.device, self.D
        f32 = dict(dtype=torch.float32, device=dev)
        self.mtp_ids = torch.zeros(2, dtype=torch.int64, device=dev)
        self.mtp_e = torch.zeros(2, D, **f32)
        self.mtp_cat = torch.zeros(2, 2 * D, **f32)
        self.a_cat = self._act(2 * D)
        self.mtp_x = torch.zeros(2, D, **f32)
        nd = self.draft_head.rows if self.draft_head is not None else self.vocab
        self.mtp_logits = torch.zeros(2, nd, **f32)
        self.draft = ops.ArgmaxDraft(nd, 2, dev, id_map=self.draft_map)

    def _plans(self, T: int) -> list:
        if T in self.plans:
            return self.plans[T]
        plans = []
        for layer in self.layers:
            m = layer.mats
            if layer.full:
                a = K.GemvPlan([(m["attn_q"], self.qg, False), (m["attn_k"], self.kr, False),
                                (m["attn_v"], self.vr, False)], self.a_hid, T)
                b = K.GemvPlan([(m["attn_output"], self.x, True)], self.a_att, T)
            else:
                a = K.GemvPlan([(m["attn_qkv"], self.qkv, False), (m["attn_gate"], self.z, False),
                                (m["ssm_beta"], self.beta, False), (m["ssm_alpha"], self.alpha, False)],
                               self.a_hid, T)
                b = K.GemvPlan([(m["ssm_out"], self.x, True)], self.a_gdn, T)
            gu = K.GemvPlan([(layer.gate, self.g, False), (layer.up, self.u, False)], self.a_hid, T)
            dn = K.GemvPlan([(layer.down, self.x, True)], self.a_ff, T)
            plans.append((a, b, gu, dn))
        self.plans[T] = plans
        return plans

    def _head(self, T: int) -> K.GemvPlan:
        plan = self.heads.get(T)
        if plan is None:
            plan = self.heads[T] = K.GemvPlan([(self.head, self.logits, False)], self.a_hid, T)
        return plan

    def _embed(self, ids: torch.Tensor, n: int, out: torch.Tensor) -> None:
        K.launch("embed_q4k", n, 256, (self.embd_ptr, K.ptr(ids), np.int32(self.D), K.ptr(out)))

    # ------------------------------------------------------------------ decode step
    def _issue_step(self, T: int, sample: bool = True) -> None:
        """Kernels of one decode step for tokens ids[:T] at positions ctl[1]..ctl[1]+T-1."""
        c = self.cfg
        plans = self._plans(T)
        head = self._head(T)
        self._embed(self.ids, T, self.x)
        eps = float(c.rms_eps)
        for layer, (pa, pb, pgu, pdn) in zip(self.layers, plans):
            K.quant_a8(self.x, self.a_hid, n=T, norm_w=layer.attn_norm, eps=eps)
            pa()
            if layer.full:
                v = layer.vecs
                ops.attn_prep(T, self.qg, self.kr, self.vr, v["attn_q_norm"], v["attn_k_norm"], eps,
                              float(c.rope_base), int(c.rope_dim), self.ctl, self.qrot, self.kv[layer.idx], self.att)
                ops.attn_decode(T, self.qrot, self.kv[layer.idx], self.ctl, ATT_CHUNK, self.nsplit,
                                ops.HEAD_DIM_ATT, self.pm, self.pl, self.po, self.att)
                ops.attn_combine(T, self.pm, self.pl, self.po, self.nsplit, self.qg, self.a_att, self.att)
            else:
                v = layer.vecs
                ops.gdn_step(T, self.qkv, self.z, self.beta, self.alpha, v["conv"], v["ssm_a"], v["dt_bias"],
                             v["ssm_norm"], eps, self.S[layer.idx], self.conv[layer.idx], self.ctl, self.a_gdn,
                             self.gdn, self.slots)
            pb()
            K.quant_a8(self.x, self.a_hid, n=T, norm_w=layer.post_norm, eps=eps)
            pgu()
            K.quant_a8(self.g, self.a_ff, n=T, x2=self.u)
            pdn()
        K.quant_a8(self.x, self.a_hid, n=T, norm_w=self.out_norm, eps=eps)
        head()
        if sample:
            self.sampler(self.logits, T, self.ctl, self.ids)
            ops.advance_ctl(self.ctl, T, self.slots)

    def _mtp_plan_set(self):
        if self.mtp_plans is None:
            mtp = self.mtp
            m = mtp.mats
            self.mtp_plans = (
                K.GemvPlan([(m["eh_proj"], self.mtp_x, False)], self.a_cat, 2),
                K.GemvPlan([(m["attn_q"], self.qg, False), (m["attn_k"], self.kr, False),
                            (m["attn_v"], self.vr, False)], self.a_hid, 2),
                K.GemvPlan([(m["attn_output"], self.mtp_x, True)], self.a_att, 2),
                K.GemvPlan([(mtp.gate, self.g, False), (mtp.up, self.u, False)], self.a_hid, 2),
                K.GemvPlan([(mtp.down, self.mtp_x, True)], self.a_ff, 2),
                K.GemvPlan([(self.draft_head or self.head, self.mtp_logits, False)], self.a_hid, 2),
            )
        return self.mtp_plans

    def _issue_mtp_step(self) -> None:
        """Speculative step: trunk on [pending, draft], sample both rows, verify the draft on device,
        then run the MTP block on the accepted rows to propose the next draft (ids[1])."""
        c = self.cfg
        eps = float(c.rms_eps)
        mtp = self.mtp
        v = mtp.vecs
        eh, pa, pb, pgu, pdn, head = self._mtp_plan_set()
        self._issue_step(2, sample=False)
        self.sampler(self.logits, 2, self.ctl, self.samp)
        ops.mtp_verify(self.ids, self.samp, self.mtp_ids, self.ctl, self.ctl_m, self.step_out, self.acc,
                       self.out_log, self.slots)
        self._embed(self.mtp_ids, 2, self.mtp_e)
        ops.mtp_concat(2, self.mtp_e, self.x, v["enorm"], self.out_norm, v["hnorm"], eps, self.mtp_cat)
        K.quant_a8(self.mtp_cat, self.a_cat, n=2)
        eh()
        K.quant_a8(self.mtp_x, self.a_hid, n=2, norm_w=mtp.attn_norm, eps=eps)
        pa()
        kv = self.kv[mtp.idx]
        ops.attn_prep(2, self.qg, self.kr, self.vr, v["attn_q_norm"], v["attn_k_norm"], eps, float(c.rope_base),
                      int(c.rope_dim), self.ctl_m, self.qrot, kv, self.att)
        ops.attn_decode(2, self.qrot, kv, self.ctl_m, ATT_CHUNK, self.nsplit, ops.HEAD_DIM_ATT, self.pm,
                        self.pl, self.po, self.att)
        ops.attn_combine(2, self.pm, self.pl, self.po, self.nsplit, self.qg, self.a_att, self.att)
        pb()
        K.quant_a8(self.mtp_x, self.a_hid, n=2, norm_w=mtp.post_norm, eps=eps)
        pgu()
        K.quant_a8(self.g, self.a_ff, n=2, x2=self.u)
        pdn()
        K.quant_a8(self.mtp_x, self.a_hid, n=2, norm_w=v["shared_head_norm"], eps=eps)
        head()
        self.draft(self.mtp_logits, 2, self.acc, self.ids)

    def _capture(self, key, fn) -> torch.cuda.CUDAGraph:
        """Warm ``fn`` up on a side stream, then capture it; every device buffer a step advances is
        restored afterwards, so capturing has no visible effect."""
        saved = [(t, t.clone()) for t in (self.ctl, self.ids, self.ctl_m, self.step_out, self.acc, self.samp)]
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        for t, v in saved:
            t.copy_(v)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        for t, v in saved:
            t.copy_(v)
        self.graphs[key] = g
        return g

    def _graph(self, T) -> torch.cuda.CUDAGraph:
        if T == "mtp":
            return self._graph_mtp()
        g = self.graphs.get(T)
        if g is not None:
            return g

        def plain():
            self._issue_step(T)
            if T == 1:
                ops.log_token(self.ids, self.ctl, self.out_log)
        return self._capture(T, plain)

    def _graph_mtp(self) -> torch.cuda.CUDAGraph:
        g = self.graphs.get("mtp")
        return g if g is not None else self._capture("mtp", self._issue_mtp_step)

    @property
    def has_mtp(self) -> bool:
        return self.mtp is not None

    def capture(self) -> None:
        """Capture the decode graph(s); call once after loading, before any request."""
        if self.use_graphs:
            self.reset()
            self._graph(1)
            if self.has_mtp:
                self._graph_mtp()
            self.reset()

    @torch.no_grad()
    def bench_decode(self, steps: int = 32, pos: int = 0, speculative: bool = False) -> float:
        """Seconds per decode step (graph replay incl. sampling) at position ``pos``; with
        ``speculative`` the MTP step (2-token verify + draft) is timed instead."""
        g = self._graph("mtp") if speculative else self._graph(1)
        self._set_ctl(0, pos)
        self.ctl[3] = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            g.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / steps

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        for t in self.S.values():
            t.zero_()
        for t in self.conv.values():
            t.zero_()
        self.ctl.zero_()
        self.ctl_m.zero_()
        self.pos = 0
        self.slot = 0

    def _set_ctl(self, slot: int, pos: int) -> None:
        self.ctl[0] = slot
        self.ctl[1] = pos
        self.slot, self.pos = slot, pos

    # ------------------------------------------------------------------ prefill
    def _lin(self, h: torch.Tensor, qt: K.QTensor) -> torch.Tensor:
        """``h @ W.T`` in fp16 with ``W`` dequantized into the bounded buffer (row chunks if needed)."""
        cols = qt.cols
        if qt.rows * cols <= self._deq.numel():
            return F.linear(h, qt.dequant(self._deq[: qt.rows * cols].view(qt.rows, cols)))
        out = torch.empty(h.shape[0], qt.rows, dtype=torch.float16, device=self.device)
        step = max(8, self._deq.numel() // cols // 8 * 8)
        for r0 in range(0, qt.rows, step):
            nr = min(step, qt.rows - r0)
            w = qt.dequant(self._deq[: nr * cols].view(nr, cols), row0=r0, nrows=nr)
            out[:, r0:r0 + nr] = F.linear(h, w)
        return out

    def _rms16(self, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        out = torch.empty(x.shape[0], x.shape[1], dtype=torch.float16, device=self.device)
        return ops.rms_f16(x.contiguous(), w, eps, out)

    @torch.no_grad()
    def _prefill_chunk(self, ids: torch.Tensor, p0: int) -> torch.Tensor:
        """Run tokens ``ids`` at positions p0.. through the trunk; returns x [n, hidden] (fp32)."""
        c = self.cfg
        n = int(ids.numel())
        eps = float(c.rms_eps)
        x = torch.empty(n, self.D, dtype=torch.float32, device=self.device)
        self._embed(ids, n, x)
        self.ctl[1] = p0
        for layer in self.layers:
            m, v = layer.mats, layer.vecs
            h = self._rms16(x, layer.attn_norm, eps)
            if layer.full:
                self._prefill_attn(layer, h, x, p0)
            else:
                qkv = self._lin(h, m["attn_qkv"])                                 # fp16 [n, conv_dim]
                z = self._lin(h, m["attn_gate"])
                braw = self._lin(h, m["ssm_beta"]).contiguous()
                araw = self._lin(h, m["ssm_alpha"]).contiguous()
                out = torch.empty(n, self.gdn.value_dim, dtype=torch.float16, device=self.device)
                hist = self.conv[layer.idx][self.slot % self.slots.nsc]
                ws = self._gdn_ws(n)
                ops.gdn_prefill3(n, qkv, z, braw, araw, v["conv"], hist, v["ssm_a"], v["dt_bias"], v["ssm_norm"],
                                 eps, self.S[layer.idx], self.ctl, out, ws, self.gdn, self.slots)
                hist.copy_(torch.cat([hist, qkv[-3:].float()], 0)[-3:])            # raw inputs of the last 3 tokens
                del qkv, z
                x += self._lin(out, m["ssm_out"])
            self._prefill_mlp(layer, x)
        return x

    def _prefill_attn(self, layer: _Layer, h: torch.Tensor, x: torch.Tensor, p0: int) -> None:
        """Full-attention block on normed input ``h`` [n, hidden] fp16; adds into ``x``; K/V cached at p0.."""
        c, m, v = self.cfg, layer.mats, layer.vecs
        n = h.shape[0]
        nq, hd = self.att.nq, ops.HEAD_DIM_ATT
        eps = float(c.rms_eps)
        qg = self._lin(h, m["attn_q"]).float()
        kr = self._lin(h, m["attn_k"]).float()
        vr = self._lin(h, m["attn_v"]).float()
        q_out = torch.empty(n, nq, hd, dtype=torch.float32, device=self.device)
        kv = self.kv[layer.idx]
        self.ctl[1] = p0
        ops.attn_prep(n, qg, kr, vr, v["attn_q_norm"], v["attn_k_norm"], eps, float(c.rope_base),
                      int(c.rope_dim), self.ctl, q_out, kv, self.att)
        L = p0 + n
        kc, vc = kv.fp16(L)
        q = q_out.half().transpose(0, 1).unsqueeze(0)                    # [1, nq, n, 256]
        k = kc.transpose(0, 1).unsqueeze(0)                              # [1, nkv, L, 256]
        vv = vc.transpose(0, 1).unsqueeze(0)
        o = _sdpa_causal(q, k, vv, n, L)                                  # [1, nq, n, 256]
        o = o.squeeze(0).transpose(0, 1).float()                           # [n, nq, 256]
        gate = qg.view(n, nq, 2 * hd)[:, :, hd:]
        o = (o * torch.sigmoid(gate)).reshape(n, nq * hd).half()
        del qg, kr, vr, q_out, gate
        x += self._lin(o, m["attn_output"])

    def _prefill_mlp(self, layer: _Layer, x: torch.Tensor) -> None:
        h2 = self._rms16(x, layer.post_norm, float(self.cfg.rms_eps))
        act = self._lin(h2, layer.gate)
        ops.silu_mul_f16(act, self._lin(h2, layer.up))
        del h2
        x += self._lin(act, layer.down)

    def _gdn_ws(self, n: int) -> dict:
        ws = getattr(self, "_gdn_wsp", None)
        if ws is None or ws["qn"].shape[0] < n:
            ws = self._gdn_wsp = ops.gdn_workspace(max(n, self.prefill_chunk), self.device, self.gdn)
        return {k: t[:n] for k, t in ws.items()}

    def _mtp_input(self, x_main: torch.Tensor, next_ids: torch.Tensor, post_norm: bool = True) -> torch.Tensor:
        """eh_proj input [n, 2 hidden] fp32 = [enorm(embed(next)), hnorm(h)], h = final-normed trunk output."""
        eps = float(self.cfg.rms_eps)
        v = self.mtp.vecs
        n = x_main.shape[0]
        e = torch.empty(n, self.D, dtype=torch.float32, device=self.device)
        self._embed(next_ids, n, e)

        def rms(t, w):
            return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * w

        hid = rms(x_main, self.out_norm) if post_norm else x_main
        return torch.cat([rms(e, v["enorm"]), rms(hid, v["hnorm"])], dim=-1)

    @torch.no_grad()
    def _prefill_mtp(self, x_main: torch.Tensor, next_ids: torch.Tensor, p0: int, post_norm: bool = True
                     ) -> torch.Tensor:
        """MTP block for positions p0..p0+n-1 (inputs h_i, embed(token_{i+1})); fills its KV cache and
        returns the shared-head-normed output [n, hidden] fp32 (logits = head(out))."""
        mtp = self.mtp
        inp = self._mtp_input(x_main, next_ids, post_norm).half()
        x = self._lin(inp, mtp.mats["eh_proj"]).float()
        del inp
        h = self._rms16(x, mtp.attn_norm, float(self.cfg.rms_eps))
        self._prefill_attn(mtp, h, x, p0)
        self._prefill_mlp(mtp, x)
        eps = float(self.cfg.rms_eps)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * mtp.vecs["shared_head_norm"]

    @torch.no_grad()
    def head_logits(self, hn: torch.Tensor) -> torch.Tensor:
        """lm_head over rows of already-normed hidden ``hn`` [n, hidden] (GEMV, 4 rows at a time)."""
        n = hn.shape[0]
        out = torch.empty(n, self.vocab, dtype=torch.float32, device=self.device)
        for r0 in range(0, n, 4):
            rows = min(4, n - r0)
            K.quant_a8(hn[r0:r0 + rows].contiguous(), self.a_hid, n=rows)
            self._head(rows)()
            out[r0:r0 + rows].copy_(self.logits[:rows])
        return out

    @torch.no_grad()
    def prefill(self, ids: Sequence[int], mtp: bool = True) -> None:
        """Process ``ids`` from position 0; leaves the next-token logits in ``self.logits[0]``
        and the first sampled token in ``self.ids[0]`` (sampler params must be set)."""
        n = len(ids)
        if n == 0:
            raise ValueError("empty prompt")
        if n + 1 >= self.max_ctx:
            raise ValueError(f"prompt of {n} tokens does not fit max_ctx={self.max_ctx}")
        self.reset()
        dev_ids = torch.tensor(list(ids), dtype=torch.int64, device=self.device)
        x_last = None
        use_mtp = self.has_mtp and mtp
        for p0 in range(0, n, self.prefill_chunk):
            chunk = dev_ids[p0:p0 + self.prefill_chunk]
            x = self._prefill_chunk(chunk, p0)
            x_last = x[-1:].clone()
            if use_mtp:
                # MTP cache rows p0.. whose next token is still inside the prompt
                rows = x.shape[0] - (1 if p0 + x.shape[0] == n else 0)
                if rows > 0:
                    self._prefill_mtp(x[:rows], dev_ids[p0 + 1:p0 + 1 + rows], p0)
            del x
        self.x[:1].copy_(x_last)
        K.quant_a8(self.x, self.a_hid, n=1, norm_w=self.out_norm, eps=float(self.cfg.rms_eps))
        self._head(1)()
        self._set_ctl(self.slot, n)
        self.sampler(self.logits, 1, self.ctl, self.ids)
        if use_mtp:
            # bootstrap: MTP row n-1 = (h_{n-1}, first sampled token) -> first draft in ids[1]
            hm = self._prefill_mtp(x_last, self.ids[:1].clone(), n - 1)
            logits = self.head_logits(hm)
            self.ids[1] = logits[0].argmax()
            self._set_ctl(self.slot, n)
        self.ctl[3] = 0

    # ------------------------------------------------------------------ generate
    @torch.no_grad()
    def generate(self, prompt_ids: Sequence[int], params: SamplingParams, *, max_new_tokens: int = 256,
                 stop_ids: Sequence[int] = (), on_token: Callable[[int], bool | None] | None = None,
                 speculative: bool = True) -> tuple[list[int], GenerationStats]:
        stats = GenerationStats(prompt_tokens=len(prompt_ids))
        seed = params.seed if params.seed is not None and params.seed >= 0 else int(time.time_ns() & 0xFFFFFFFF)
        self.sampler.set(params.temperature, params.top_k, params.top_p, params.min_p, seed)
        stop = set(int(t) for t in stop_ids)
        use_mtp = self.has_mtp and speculative and self.use_graphs
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.prefill(prompt_ids, mtp=use_mtp)
        first = int(self.ids[0].item())
        stats.prefill_s = time.perf_counter() - t0
        out: list[int] = []
        t1 = time.perf_counter()
        tok = first
        budget = min(max_new_tokens, self.max_ctx - len(prompt_ids) - 3)
        if use_mtp:
            out, reason = self._decode_mtp(first, budget, stop, on_token)
            stats.finish_reason = reason
            stats.completion_tokens = len(out)
            stats.decode_s = time.perf_counter() - t1
            return out, stats
        graph = self.graphs.get(1) if self.use_graphs else None
        if self.use_graphs and graph is None:
            raise RuntimeError("call capture() before generate()")
        host_ids = torch.empty(1, dtype=torch.int64, pin_memory=True)
        while True:
            if tok in stop:
                stats.finish_reason = "stop"
                break
            out.append(tok)
            if on_token is not None and on_token(tok) is False:
                stats.finish_reason = "stop"
                break
            if len(out) >= budget:
                stats.finish_reason = "length"
                break
            if graph is not None:
                graph.replay()
            else:
                self._issue_step(1)
            host_ids.copy_(self.ids[:1], non_blocking=True)
            torch.cuda.current_stream().synchronize()
            tok = int(host_ids[0])
            self.pos += 1
        stats.completion_tokens = len(out)
        stats.decode_s = time.perf_counter() - t1
        return out, stats

    def _decode_mtp(self, first: int, budget: int, stop: set, on_token) -> tuple[list[int], str]:
        graph = self.graphs.get("mtp")
        if graph is None:
            raise RuntimeError("call capture() before generate()")
        host = torch.empty(4, dtype=torch.int64, pin_memory=True)
        out: list[int] = []

        def emit(t: int) -> str | None:
            if t in stop:
                return "stop"
            out.append(t)
            if on_token is not None and on_token(t) is False:
                return "stop"
            if len(out) >= budget:
                return "length"
            return None

        reason = emit(first)
        steps = acc = 0
        while reason is None:
            graph.replay()
            host.copy_(self.step_out, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            n = int(host[0])
            steps += 1
            acc += n - 1
            reason = emit(int(host[1]))
            if reason is None and n == 2:
                reason = emit(int(host[2]))
        self.stats_steps += steps
        self.stats_accepted += acc
        self.last_accept_rate = acc / steps if steps else 0.0
        return out, reason


def _sdpa_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n: int, L: int) -> torch.Tensor:
    """Causal attention for queries at positions L-n..L-1 over keys 0..L-1 (GQA)."""
    rep = q.shape[1] // k.shape[1]
    if n == L:
        try:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        except (TypeError, RuntimeError):
            return F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                                  is_causal=True)
    # queries at the end of the key range: lower-right aligned causal mask; CausalBias keeps the
    # flash / mem-efficient kernels (a dense boolean mask forces the slow masked path)
    try:
        from torch.nn.attention.bias import causal_lower_right

        return F.scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(n, L), enable_gqa=True)
    except (ImportError, TypeError, RuntimeError, ValueError):
        pass
    try:
        from torch.nn.attention.bias import causal_lower_right

        return F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                              attn_mask=causal_lower_right(n, L))
    except (ImportError, TypeError, RuntimeError, ValueError):
        pass
    mask = torch.ones(n, L, dtype=torch.bool, device=q.device).tril(diagonal=L - n)
    return F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                          attn_mask=mask)
