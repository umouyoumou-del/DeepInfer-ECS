"""A long-context session whose KV streams to disk as it is encoded, and can be resumed.

:class:`StreamingLongContext` is :class:`~deepinfer.moe.deepseek_longctx.DeepSeekLongContext`
with a :class:`~deepinfer.moe.latent_stream.StreamedLatentCache`: prefill runs the parent's
own ``_run`` one block at a time (the same blocks, the same arithmetic - only the cache
changed), hands each finished block to the disk writer, and every ``checkpoint_every`` blocks
writes ``state.json`` + ``tokens.bin`` next to the layer files.  :meth:`resume` reopens such a
directory and the next ``prefill`` call continues after the last checkpoint, so a 10M-token
encoding that takes hours on a shared GPU can be stopped at any time.

Only bounded encoding is supported (``encode_window`` is required): that is what keeps the
working set of prefill inside the ring.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch

from deepinfer.moe import deepseek_longctx
from deepinfer.moe.deepseek_longctx import DeepSeekLongContext
from deepinfer.moe.latent_mla import DualChunkPositions
from deepinfer.moe.latent_stream import CHUNK, GpuYield, StreamedLatentCache, TokenArray

STATE = "state.json"
TOKENS = "tokens.bin"
FORMAT = 1


def ring_slots(encode_window: int, chunk: int = CHUNK) -> int:
    """Ring size for a window: the window, the block being written and two blocks of slack."""

    window = -(-int(encode_window) // chunk) * chunk
    return window + 3 * chunk


class StreamingLongContext(DeepSeekLongContext):
    """DeepSeekLongContext over a GPU ring + layer files; see the module docstring."""

    def __init__(
        self,
        runtime,
        *,
        capacity: int,
        directory: str,
        kv_dtype: str = "fp8",
        positions: DualChunkPositions | None = None,
        prefill_chunk: int = CHUNK,
        tile_tokens: int = 32768,
        encode_window: int,
        encode_sink: int = 64,
        ring: int | None = None,
        create: bool = True,
        checkpoint_every: int = 8,
        meta: dict | None = None,
        yielder: GpuYield | None = None,
    ) -> None:
        if encode_window is None:
            raise ValueError("a streaming session needs bounded encoding (encode_window)")
        if int(prefill_chunk) != CHUNK:
            raise ValueError(f"prefill_chunk must be {CHUNK}, the file chunk")
        super().__init__(
            runtime, capacity=1, kv_dtype=kv_dtype, positions=positions, prefill_chunk=prefill_chunk,
            tile_tokens=tile_tokens, encode_window=encode_window, encode_sink=encode_sink,
        )
        self.directory = directory
        self.capacity = int(capacity)
        self.cache = StreamedLatentCache(
            num_layers=len(self.layers), capacity=self.capacity, kv_dtype=kv_dtype, device=runtime.device,
            directory=directory, ring=ring or ring_slots(encode_window), sink=encode_sink, create=create,
        )
        self.slot_tokens = TokenArray(self.capacity)
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.meta = dict(meta or {})
        self.yielder = yielder
        self._tokens_saved = 0
        self._blocks_since_checkpoint = 0
        self.checkpoints = 0
        self.checkpoint_seconds = 0.0
        # wall time spent in prefill over every run of this directory, and the part of it spent
        # paused for other GPU users; both are kept in state.json
        self.prefill_seconds = 0.0
        self.paused_seconds = 0.0

    # ------------------------------------------------------------- prefill

    @torch.inference_mode()
    def prefill(
        self,
        ids: Sequence[int] | torch.Tensor,
        *,
        progress: Callable[[int, int, float], None] | None = None,
        bounded: bool = True,
    ) -> torch.Tensor:
        """Append ``ids`` block by block (same blocks as the parent), streaming each to disk."""

        if not bounded:
            raise ValueError("a streaming session only encodes with the bounded window")
        ids = torch.as_tensor(ids, dtype=torch.long).view(-1)
        start = self.next_position
        if self.cache.length != start:
            raise ValueError("a streaming session appends at the end only (no insertions)")
        began = time.perf_counter()
        logits = None
        patched = self._patch_yield()
        clock = time.perf_counter()
        paused = self.yielder.paused if self.yielder is not None else 0.0
        try:
            for block_start, block_length in self._blocks(start, ids.numel()):
                local = block_start - start
                slot = self.cache.length
                logits = DeepSeekLongContext._run(
                    self, ids[local : local + block_length], block_start, context=None, progress=None, bounded=True,
                )
                self.next_position = block_start + block_length
                self.cache.commit(slot, block_length)
                now = time.perf_counter()
                self.prefill_seconds += now - clock
                clock = now
                if self.yielder is not None:
                    self.paused_seconds += self.yielder.paused - paused
                    paused = self.yielder.paused
                self._blocks_since_checkpoint += 1
                if self._blocks_since_checkpoint >= self.checkpoint_every:
                    self.checkpoint()
                if progress is not None:
                    progress(local + block_length, ids.numel(), time.perf_counter() - began)
        finally:
            self._unpatch_yield(patched)
        self.checkpoint()
        return logits

    def _patch_yield(self):
        """Let the shared-GPU yield point run between layers (moe_prefill / prefill_attention are called per layer)."""

        if self.yielder is None:
            return None
        originals = (deepseek_longctx.prefill_attention, deepseek_longctx.moe_prefill)
        yielder = self.yielder

        def attention(*args, **kwargs):
            yielder.point()
            return originals[0](*args, **kwargs)

        def moe(*args, **kwargs):
            yielder.point()
            return originals[1](*args, **kwargs)

        deepseek_longctx.prefill_attention, deepseek_longctx.moe_prefill = attention, moe
        return originals

    @staticmethod
    def _unpatch_yield(originals) -> None:
        if originals is not None:
            deepseek_longctx.prefill_attention, deepseek_longctx.moe_prefill = originals

    # ------------------------------------------------------------- persistence

    def checkpoint(self) -> None:
        """Flush the disk writer, then record how far the files are valid."""

        began = time.perf_counter()
        self.cache.flush()
        durable = self.cache.durable
        if durable < self.cache.length:
            raise RuntimeError("the writer did not reach the end of the cache")
        tokens_path = os.path.join(self.directory, TOKENS)
        with open(tokens_path, "r+b" if os.path.exists(tokens_path) else "wb") as handle:
            handle.seek(self._tokens_saved * 4)
            handle.truncate()
            handle.write(self.slot_tokens.data[self._tokens_saved : durable].astype(np.int32).tobytes())
            handle.flush()
            os.fsync(handle.fileno())
        self._tokens_saved = durable
        state = {
            "format": FORMAT,
            "length": durable,
            "next_position": int(self.next_position),
            "extents": [list(map(int, e)) for e in self.extents],
            "capacity": self.capacity,
            "kv_dtype": self.cache.kv_dtype,
            "num_layers": self.cache.num_layers,
            "ring": self.cache.ring,
            "chunk": self.cache.chunk,
            "trained": self.positions.trained,
            "dca_chunk": self.positions.chunk,
            "far": self.positions.far,
            "encode_window": self.encode_window,
            "encode_sink": self.encode_sink,
            "prefill_chunk": self.prefill_chunk,
            "tile_tokens": self.tile_tokens,
            "prefill_seconds": round(self.prefill_seconds, 1),
            "paused_seconds": round(self.paused_seconds, 1),
            "meta": self.meta,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        temporary = os.path.join(self.directory, STATE + ".tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, os.path.join(self.directory, STATE))
        self._blocks_since_checkpoint = 0
        self.checkpoints += 1
        self.checkpoint_seconds += time.perf_counter() - began

    @staticmethod
    def read_state(directory: str) -> dict | None:
        path = os.path.join(directory, STATE)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    @classmethod
    def resume(cls, runtime, directory: str, *, yielder: GpuYield | None = None, **overrides) -> StreamingLongContext:
        """Reopen a checkpointed directory; prefill continues after its last checkpoint."""

        state = cls.read_state(directory)
        if state is None or state.get("format") != FORMAT:
            raise ValueError(f"no resumable state in {directory}")
        positions = DualChunkPositions(int(state["trained"]), int(state["dca_chunk"]), int(state["far"]))
        session = cls(
            runtime, capacity=int(state["capacity"]), directory=directory, kv_dtype=state["kv_dtype"],
            positions=positions, prefill_chunk=int(state["prefill_chunk"]), tile_tokens=int(state["tile_tokens"]),
            encode_window=int(state["encode_window"]), encode_sink=int(state["encode_sink"]),
            ring=int(state["ring"]), create=False, meta=state.get("meta"), yielder=yielder, **overrides,
        )
        length = int(state["length"])
        session.cache.reload_ring(length)
        session.extents = [list(map(int, e)) for e in state["extents"]]
        session.next_position = int(state["next_position"])
        tokens = np.fromfile(os.path.join(directory, TOKENS), dtype=np.int32, count=length)
        if tokens.shape[0] != length:
            raise ValueError("tokens.bin is shorter than the checkpointed cache")
        session.slot_tokens = TokenArray(session.capacity, tokens)
        session._tokens_saved = length
        session.prefill_seconds = float(state.get("prefill_seconds", 0.0))
        session.paused_seconds = float(state.get("paused_seconds", 0.0))
        return session

    def close(self) -> None:
        self.cache.close()
