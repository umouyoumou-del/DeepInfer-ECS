"""Ten million tokens of latent KV on a small box: a GPU window ring and one file per layer.

The box this was built for (NVIDIA A2, 2026-11-27): 15 GiB of VRAM of which another service
holds 4.2 GiB, 19.5 GiB of RAM, and a virtual disk that reads 34-80 MB/s and writes ~34 MB/s
with O_DIRECT.  A 10M-token latent fp8 cache is 17,712 B a token, 165 GiB: only the disk can
hold it.  The two phases of the long-context path need very different things from it:

* **prefill** with bounded encoding (``encode_window``) reads nothing but the first
  ``encode_sink`` slots and the last ``encode_window`` slots before its block.
  :class:`StreamedLatentCache` keeps exactly those on the GPU - the sink plus a ring of the
  most recent slots - and appends every finished block to disk behind the computation;
* **locate** reads every slot of every layer.  :class:`LayerStage` holds one layer of the
  whole sequence (as much as fits in VRAM, the rest in pinned RAM) for the unchanged
  :func:`~deepinfer.moe.latent_locate.locate_attention`, and :mod:`latent_batch` runs every
  pending query through that layer while it is staged, so one pass over the disk serves all
  of them.

Every disk access bypasses the page cache (O_DIRECT).  The earlier mapped-file tier went
through it, and the pages of a 165 GiB file pushed the model's experts out of RAM: each 16K
prefill block then read 9.65 GiB of weights back from the disk, ~41 h for 10M.

File layout: ``layer_LL.bin`` per layer, chunks of :data:`CHUNK` slots, each chunk
``[latent C x 512 (fp8 bytes, or fp16) | scale C x 4 fp32 (fp8 only) | pe C x 64 fp16]``.
Prefill blocks are 16K-aligned (DCA pieces start at multiples of 96K), so a block is a chunk.
The bytes are the ones :class:`~deepinfer.moe.latent_mla.LatentKVCache` would hold: the same
``quantize_fp8_groups`` output, so a staged layer is bit-identical to a resident cache.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import queue
import threading
import time
from collections.abc import Sequence

import numpy as np
import torch

from deepinfer.moe.latent_mla import (
    FP8_GROUP,
    LATENT_DIM,
    ROPE_DIM,
    LatentKVCache,
    dequantize_fp8_groups,
    quantize_fp8_groups,
)

CHUNK = 16384
ALIGN = 4096
_GIB = 2**30


# ------------------------------------------------------------------ host memory


class HostBuffer:
    """Page-aligned, page-locked host bytes of exactly ``nbytes``.

    O_DIRECT needs aligned buffers and torch's pinned allocator rounds requests up to a power
    of two (a 277 MiB write buffer would pin 512 MiB on a 19.5 GiB box), so this maps
    anonymous memory and registers it with CUDA, unregistering it in :meth:`close`.
    """

    def __init__(self, nbytes: int, *, pin: bool = True) -> None:
        self.nbytes = int(nbytes)
        self._map = mmap.mmap(-1, max(self.nbytes, ALIGN))
        self.array = np.frombuffer(self._map, dtype=np.uint8, count=self.nbytes)
        self.pointer = self.array.ctypes.data
        self.pinned = False
        if pin and self.nbytes:
            cudart = torch.cuda.cudart()
            error = cudart.cudaHostRegister(self.pointer, self.nbytes, 0)
            if error != cudart.cudaError.success:
                raise RuntimeError(f"could not pin {self.nbytes / _GIB:.2f} GiB of host memory: {error}")
            self.pinned = True
        self.tensor = torch.from_numpy(self.array)

    def view(self, offset: int, count: int, dtype: torch.dtype, shape: Sequence[int]) -> torch.Tensor:
        size = torch.empty(0, dtype=dtype).element_size()
        return self.tensor[offset : offset + count * size].view(dtype).view(tuple(shape))

    def close(self) -> None:
        if self.pinned:
            torch.cuda.cudart().cudaHostUnregister(self.pointer)
            self.pinned = False
        self.tensor = self.array = None  # type: ignore[assignment]
        try:
            self._map.close()
        except BufferError:  # a view still exists; the mapping goes when it does
            pass


# ------------------------------------------------------------------ token ids


class TokenArray:
    """``slot_tokens`` as int32 instead of a Python list (10M ints are ~360 MB of objects).

    Supports what :class:`~deepinfer.moe.deepseek_longctx.DeepSeekLongContext` and the
    re-read code do with the list: ``len``, slicing (returns a list), ``extend``, slice
    assignment and ``del tokens[n:]``.
    """

    def __init__(self, capacity: int, values: Sequence[int] = ()) -> None:
        self.data = np.full(max(1, int(capacity)), -1, dtype=np.int32)
        self.size = 0
        if len(values):
            self.extend(values)

    def _grow(self, size: int) -> None:
        if size > self.data.shape[0]:
            grown = np.full(max(size, self.data.shape[0] * 2), -1, dtype=np.int32)
            grown[: self.size] = self.data[: self.size]
            self.data = grown

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.size)
            return self.data[start:stop:step].tolist()
        if index < 0:
            index += self.size
        if not 0 <= index < self.size:
            raise IndexError(index)
        return int(self.data[index])

    def __setitem__(self, index, values) -> None:
        if not isinstance(index, slice) or index.step not in (None, 1):
            raise TypeError("TokenArray supports contiguous slice assignment only")
        start = 0 if index.start is None else int(index.start)
        stop = self.size if index.stop is None else int(index.stop)
        values = np.asarray(values, dtype=np.int32)
        if stop - start != values.shape[0]:
            # list semantics: replacing [start, stop) with a different count shifts the tail;
            # the session only ever writes at or past the end, where that is a plain extend
            if stop < self.size:
                raise ValueError("TokenArray cannot resize the middle of the sequence")
            stop = start + values.shape[0]
        self._grow(stop)
        self.data[start:stop] = values
        self.size = max(self.size, stop)

    def __delitem__(self, index) -> None:
        if not isinstance(index, slice) or index.stop is not None or index.step not in (None, 1):
            raise TypeError("TokenArray supports del tokens[n:] only")
        start = 0 if index.start is None else int(index.start)
        self.size = min(self.size, max(0, start))

    def extend(self, values) -> None:
        values = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=np.int32)
        self._grow(self.size + values.shape[0])
        self.data[self.size : self.size + values.shape[0]] = values
        self.size += values.shape[0]

    def tolist(self) -> list[int]:
        return self.data[: self.size].tolist()


# ------------------------------------------------------------------ files


def chunk_layout(kv_dtype: str, chunk: int = CHUNK) -> dict:
    """Byte offsets of one chunk's three arrays; every part is a multiple of 4 KiB."""

    latent_row = LATENT_DIM * (1 if kv_dtype == "fp8" else 2)
    scale_row = (LATENT_DIM // FP8_GROUP) * 4 if kv_dtype == "fp8" else 0
    pe_row = ROPE_DIM * 2
    latent, scale, pe = chunk * latent_row, chunk * scale_row, chunk * pe_row
    for part in (latent, scale, pe):
        if part % ALIGN:
            raise ValueError(f"chunk of {chunk} slots does not keep the arrays {ALIGN}-aligned")
    return {
        "latent": (0, latent_row),
        "scale": (latent, scale_row),
        "pe": (latent + scale, pe_row),
        "bytes": latent + scale + pe,
    }


class LayerFiles:
    """One append-friendly file per layer, read and written with O_DIRECT.

    ``create`` preallocates every file (``posix_fallocate``), so a cache that will not fit
    fails before hours of prefill instead of after them.
    """

    def __init__(
        self,
        directory: str,
        *,
        num_layers: int,
        capacity: int,
        kv_dtype: str,
        create: bool,
        chunk: int = CHUNK,
    ) -> None:
        self.directory = directory
        self.num_layers = int(num_layers)
        self.chunk = int(chunk)
        self.kv_dtype = kv_dtype
        self.layout = chunk_layout(kv_dtype, self.chunk)
        self.chunks = -(-int(capacity) // self.chunk)
        self.file_bytes = self.chunks * self.layout["bytes"]
        os.makedirs(directory, exist_ok=True)
        flags = os.O_RDWR | getattr(os, "O_DIRECT", 0)
        self.fds: list[int] = []
        for layer in range(self.num_layers):
            path = self.path(layer)
            if create:
                fd = os.open(path, flags | os.O_CREAT, 0o600)
                if os.fstat(fd).st_size < self.file_bytes:
                    os.posix_fallocate(fd, 0, self.file_bytes)
            else:
                fd = os.open(path, flags)
            self.fds.append(fd)

    def path(self, layer: int) -> str:
        return os.path.join(self.directory, f"layer_{layer:02d}.bin")

    def buffered_fd(self, layer: int) -> int:
        """A plain (page-cached) read descriptor, for prefetching a layer while another is in use."""

        if not hasattr(self, "_buffered"):
            self._buffered: dict[int, int] = {}
        fd = self._buffered.get(layer)
        if fd is None:
            fd = self._buffered[layer] = os.open(self.path(layer), os.O_RDONLY)
        return fd

    def read_chunks_buffered(self, layer: int, first: int, view: memoryview) -> None:
        fd = self.buffered_fd(layer)
        offset = first * self.layout["bytes"]
        done = 0
        while done < len(view):
            got = os.preadv(fd, [view[done:]], offset + done)
            if got <= 0:
                raise OSError(f"{self.path(layer)} ended at chunk {first} + {done} bytes")
            done += got

    def drop_cached(self, layer: int) -> None:
        """Let the kernel drop a layer's page-cache pages (after it is staged)."""

        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(self.buffered_fd(layer), 0, 0, os.POSIX_FADV_DONTNEED)

    def write_chunk(self, layer: int, index: int, view: memoryview) -> None:
        offset = index * self.layout["bytes"]
        written = os.pwrite(self.fds[layer], view, offset)
        if written != len(view):
            raise OSError(f"short write to {self.path(layer)} chunk {index}: {written} of {len(view)}")

    def read_chunks(self, layer: int, first: int, view: memoryview) -> None:
        offset = first * self.layout["bytes"]
        done = 0
        while done < len(view):
            got = os.preadv(self.fds[layer], [view[done:]], offset + done)
            if got <= 0:
                raise OSError(f"{self.path(layer)} ended at chunk {first} + {done} bytes")
            done += got

    def sync(self) -> None:
        for fd in self.fds:
            os.fsync(fd)

    def close(self) -> None:
        for fd in self.fds + list(getattr(self, "_buffered", {}).values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds = []
        self._buffered = {}


class LayerPrefetcher:
    """Read one layer file ahead into the page cache while the current layer is computed on.

    A plain sequential read of ``[0, length)`` slots' chunks in ``piece`` bytes; the bytes are
    discarded - what is kept is the page cache, which :meth:`LayerStage.fill` then reads at
    memory speed (``buffered=True``).  The disk is the bottleneck of a locate pass whose
    queries are short, so this overlaps the next layer's reads with this layer's kernels.
    """

    def __init__(self, files: LayerFiles, length: int, *, piece: int = 32 << 20) -> None:
        self.files = files
        self.total = -(-int(length) // files.chunk) * files.layout["bytes"]
        self.piece = int(piece)
        self.thread: threading.Thread | None = None
        self.layer: int | None = None
        self.seconds = 0.0
        self._stop = False

    def start(self, layer: int) -> None:
        self.wait()
        if layer >= self.files.num_layers:
            return
        self.layer = layer
        self._stop = False
        self.thread = threading.Thread(target=self._read, args=(layer,), name=f"prefetch-{layer}", daemon=True)
        self.thread.start()

    def _read(self, layer: int) -> None:
        began = time.perf_counter()
        fd = self.files.buffered_fd(layer)
        scratch = bytearray(self.piece)
        view = memoryview(scratch)
        offset = 0
        try:
            while offset < self.total and not self._stop:
                got = os.preadv(fd, [view[: min(self.piece, self.total - offset)]], offset)
                if got <= 0:
                    break
                offset += got
        except OSError:
            pass
        self.seconds += time.perf_counter() - began

    def wait(self) -> None:
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def stop(self) -> None:
        self._stop = True
        self.wait()


# ------------------------------------------------------------------ the prefill cache


class StreamedLatentCache:
    """Sink + a ring of recent slots on the GPU; every committed chunk in :class:`LayerFiles`.

    Same contract as :class:`~deepinfer.moe.latent_mla.LatentKVCache` for what prefill uses -
    ``write``, ``tile``, ``raw_tile``, ``length``, ``capacity`` - plus :meth:`commit` (queue a
    finished block for the disk) and :meth:`flush`.  Slot ``s`` lives at ring index
    ``s % ring``; the first ``sink`` slots are also kept apart because every block attends to
    them.  A read outside the sink and the ring goes to disk (slow, counted in ``disk_reads``);
    bounded prefill never does that.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        capacity: int,
        kv_dtype: str,
        device,
        directory: str,
        ring: int,
        sink: int = 64,
        write_buffers: int = 3,
        create: bool = True,
        sync_every: int = 8,
    ) -> None:
        if kv_dtype not in ("fp8", "fp16"):
            raise ValueError(f"kv_dtype must be fp8 or fp16, got {kv_dtype!r}")
        self.num_layers = int(num_layers)
        self.capacity = int(capacity)
        self.kv_dtype = kv_dtype
        self.device = torch.device(device)
        self.sink = int(sink)
        self.files = LayerFiles(directory, num_layers=num_layers, capacity=capacity, kv_dtype=kv_dtype, create=create)
        self.chunk = self.files.chunk
        if int(ring) % self.chunk or int(ring) < 2 * self.chunk:
            raise ValueError(f"ring must be a multiple of {self.chunk} and at least two chunks")
        self.ring = int(ring)
        self.length = 0
        self.ring_hi = 0  # one past the highest slot written into the ring
        self.durable = 0  # slots [0, durable) are on disk and synced
        self.disk_reads = 0
        self.gpu_tokens = self.ring  # what the session's status lines print
        self.host_tokens = 0
        self.disk_tokens = self.capacity
        self.disk_dir = directory
        L = self.num_layers
        latent_dtype = torch.float8_e4m3fn if kv_dtype == "fp8" else torch.float16
        self.latent_dtype = latent_dtype
        self.ring_latent = torch.empty((L, self.ring, LATENT_DIM), dtype=latent_dtype, device=self.device)
        self.ring_pe = torch.empty((L, self.ring, ROPE_DIM), dtype=torch.float16, device=self.device)
        self.ring_scale = (
            torch.empty((L, self.ring, LATENT_DIM // FP8_GROUP), dtype=torch.float32, device=self.device)
            if kv_dtype == "fp8" else None
        )
        self.sink_latent = torch.empty((L, self.sink, LATENT_DIM), dtype=latent_dtype, device=self.device)
        self.sink_pe = torch.empty((L, self.sink, ROPE_DIM), dtype=torch.float16, device=self.device)
        self.sink_scale = (
            torch.empty((L, self.sink, LATENT_DIM // FP8_GROUP), dtype=torch.float32, device=self.device)
            if kv_dtype == "fp8" else None
        )
        # disk writes: a pool of host buffers, one chunk per layer each, filled on a side stream
        self._chunk_bytes = self.files.layout["bytes"]
        self._pool: queue.Queue[HostBuffer] = queue.Queue()
        self._buffers = [HostBuffer(self._chunk_bytes * L) for _ in range(int(write_buffers))]
        for buffer in self._buffers:
            self._pool.put(buffer)
        self._stream = torch.cuda.Stream(device=self.device)
        self._jobs: queue.Queue = queue.Queue()
        self._error: BaseException | None = None
        self._written = 0  # chunks written (not necessarily synced) - writer thread only
        self._sync_every = max(1, int(sync_every))
        self._done = threading.Condition()
        self._completed = 0  # highest slot end whose chunk is written, in commit order
        self._queued = 0
        self._finished = 0
        # ring chunk -> event of the side-stream copy that reads it for the disk; a later write
        # into those ring slots waits for it (streams do not order against each other)
        self._copy_events: dict[int, torch.cuda.Event] = {}
        self.write_seconds = 0.0
        self.wait_seconds = 0.0
        self._writer = threading.Thread(target=self._write_loop, name="latent-stream-writer", daemon=True)
        self._writer.start()

    # -------------------------------------------------------------- sizes

    @staticmethod
    def bytes_per_token(num_layers: int, kv_dtype: str) -> int:
        return LatentKVCache.bytes_per_token(num_layers, kv_dtype)

    def gpu_bytes(self) -> int:
        arrays = [self.ring_latent, self.ring_pe, self.ring_scale, self.sink_latent, self.sink_pe, self.sink_scale]
        arrays = [a for a in arrays if a is not None]
        return int(sum(a.numel() * a.element_size() for a in arrays if a is not None))

    def disk_bytes(self) -> int:
        return int(self.files.file_bytes * self.num_layers)

    # -------------------------------------------------------------- writes

    def write(self, layer: int, start: int, latent: torch.Tensor, pe: torch.Tensor) -> None:
        """Store fp16 ``latent [n, 512]`` and rotated ``pe [n, 64]`` at slot ``start``."""

        n = latent.shape[0]
        stop = start + n
        if stop > self.capacity:
            raise ValueError(f"cache capacity {self.capacity} exceeded ({stop})")
        if n > self.ring - self.chunk:
            raise ValueError(f"a write of {n} slots does not fit the {self.ring}-slot ring")
        if self.kv_dtype == "fp8":
            values, scale = quantize_fp8_groups(latent)
        else:
            values, scale = latent.to(torch.float16), None
        pe = pe.to(torch.float16)
        compute = torch.cuda.current_stream(self.device)
        for _, hi, index in self._ring_pieces(start, stop):
            for ring_chunk in range(index // self.chunk, -(-(index + hi - _) // self.chunk)):
                event = self._copy_events.pop(ring_chunk, None)
                if event is not None:
                    compute.wait_event(event)
        if start < self.sink:
            hi = min(stop, self.sink)
            self.sink_latent[layer, start:hi].copy_(values[: hi - start])
            self.sink_pe[layer, start:hi].copy_(pe[: hi - start])
            if scale is not None:
                self.sink_scale[layer, start:hi].copy_(scale[: hi - start])
        for lo, hi, ring_lo in self._ring_pieces(start, stop):
            a, b = lo - start, hi - start
            self.ring_latent[layer, ring_lo : ring_lo + hi - lo].copy_(values[a:b])
            self.ring_pe[layer, ring_lo : ring_lo + hi - lo].copy_(pe[a:b])
            if scale is not None:
                self.ring_scale[layer, ring_lo : ring_lo + hi - lo].copy_(scale[a:b])
        self.ring_hi = max(self.ring_hi, stop)
        self.length = max(self.length, stop)

    def _ring_pieces(self, start: int, stop: int):
        """``(slot lo, slot hi, ring index of lo)`` covering ``[start, stop)`` without wrapping."""

        slot = start
        while slot < stop:
            index = slot % self.ring
            hi = min(stop, slot + self.ring - index)
            yield slot, hi, index
            slot = hi

    def in_ring(self, start: int, stop: int) -> bool:
        return stop <= self.ring_hi and start >= self.ring_hi - self.ring

    # -------------------------------------------------------------- reads

    def raw_tile(self, layer: int, start: int, stop: int):
        """``(latent, scale_or_None, pe)`` for ``[start, stop)`` on the GPU, raw bytes."""

        parts = []
        lo = start
        if lo < self.sink:
            hi = min(stop, self.sink)
            parts.append((
                self.sink_latent[layer, lo:hi],
                None if self.sink_scale is None else self.sink_scale[layer, lo:hi],
                self.sink_pe[layer, lo:hi],
            ))
            lo = hi
        if lo < stop:
            if self.in_ring(lo, stop):
                for a, b, index in self._ring_pieces(lo, stop):
                    parts.append((
                        self.ring_latent[layer, index : index + b - a],
                        None if self.ring_scale is None else self.ring_scale[layer, index : index + b - a],
                        self.ring_pe[layer, index : index + b - a],
                    ))
            else:
                parts.append(self._disk_tile(layer, lo, stop))
        if len(parts) == 1:
            return parts[0]
        latent = torch.cat([p[0].view(torch.uint8) for p in parts]).view(parts[0][0].dtype)
        scale = None if parts[0][1] is None else torch.cat([p[1] for p in parts])
        pe = torch.cat([p[2] for p in parts])
        return latent, scale, pe

    def tile(self, layer: int, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """fp16 ``(latent [T, 512], pe [T, 64])`` for ``[start, stop)``, as LatentKVCache.tile."""

        latent, scale, pe = self.raw_tile(layer, start, stop)
        if scale is not None:
            latent = dequantize_fp8_groups(latent, scale)
        return latent, pe

    def _disk_tile(self, layer: int, start: int, stop: int):
        """Slots outside the ring, read synchronously from the layer file (needs them durable)."""

        self.flush()
        if stop > self.durable:
            raise ValueError(f"slots [{start}, {stop}) are neither in the ring nor on disk")
        self.disk_reads += 1
        first, last = start // self.chunk, -(-stop // self.chunk)
        buffer = HostBuffer((last - first) * self._chunk_bytes, pin=False)
        try:
            self.files.read_chunks(layer, first, memoryview(buffer.array))
            latent, scale, pe = _chunk_views(buffer, self.files.layout, self.chunk, last - first, self.kv_dtype)
            rows = slice(start - first * self.chunk, stop - first * self.chunk)
            out = (
                latent[rows].to(self.device),
                None if scale is None else scale[rows].to(self.device),
                pe[rows].to(self.device),
            )
            torch.cuda.current_stream(self.device).synchronize()
        finally:
            buffer.close()
        return out

    # -------------------------------------------------------------- the disk

    def commit(self, start: int, count: int) -> None:
        """Queue slots ``[start, start + count)`` of every layer for the disk.

        They must all be written (every layer) and lie in one chunk; a chunk committed in
        parts is rewritten whole each time, from the ring.  The copy to the host runs on a
        side stream after the work already queued; the writer thread waits for it.
        """

        self._raise()
        if count <= 0:
            return
        first = start // self.chunk
        if (start + count - 1) // self.chunk != first:
            raise ValueError("a commit must stay inside one chunk")
        chunk_lo = first * self.chunk
        hi = start + count
        if not self.in_ring(chunk_lo, hi):
            raise ValueError("the chunk being committed has already left the ring")
        began = time.perf_counter()
        buffer = self._pool.get()
        self.wait_seconds += time.perf_counter() - began
        layout = self.files.layout
        rows = hi - chunk_lo
        index = chunk_lo % self.ring
        compute = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(compute)
        with torch.cuda.stream(self._stream):
            for layer in range(self.num_layers):
                base = layer * self._chunk_bytes
                targets = [
                    ("latent", self.ring_latent, LATENT_DIM, self.latent_dtype),
                    ("pe", self.ring_pe, ROPE_DIM, torch.float16),
                ]
                if self.ring_scale is not None:
                    targets.append(("scale", self.ring_scale, LATENT_DIM // FP8_GROUP, torch.float32))
                for name, source, width, dtype in targets:
                    offset, _ = layout[name]
                    host = buffer.view(base + offset, rows * width, dtype, (rows, width))
                    host.copy_(source[layer, index : index + rows], non_blocking=True)
            event = torch.cuda.Event()
            event.record(self._stream)
        self._copy_events[index // self.chunk] = event
        self._queued += 1
        self._jobs.put((event, buffer, first, hi))

    def _write_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            event, buffer, index, hi = job
            try:
                event.synchronize()
                began = time.perf_counter()
                for layer in range(self.num_layers):
                    base = layer * self._chunk_bytes
                    view = memoryview(buffer.array)[base : base + self._chunk_bytes]
                    self.files.write_chunk(layer, index, view)
                self._written += 1
                if self._written % self._sync_every == 0:
                    self.files.sync()
                    synced = hi
                else:
                    synced = None
                self.write_seconds += time.perf_counter() - began
                with self._done:
                    self._completed = max(self._completed, hi)
                    if synced is not None:
                        self.durable = max(self.durable, synced)
            except BaseException as error:  # noqa: BLE001 - surfaced on the next call
                self._error = error
            finally:
                self._pool.put(buffer)
                with self._done:
                    self._finished += 1
                    self._done.notify_all()

    def _raise(self) -> None:
        if self._error is not None:
            raise RuntimeError("the KV writer failed") from self._error

    def flush(self) -> None:
        """Wait for every queued chunk, fsync, and mark it durable."""

        with self._done:
            while self._finished < self._queued and self._error is None:
                self._done.wait(timeout=1.0)
        self._raise()
        self.files.sync()
        with self._done:
            self.durable = max(self.durable, self._completed)

    def _stop_writer(self) -> None:
        if self._writer is None:
            return
        try:
            self.flush()
        finally:
            self._jobs.put(None)
            self._writer.join(timeout=60)
            self._writer = None
            for buffer in self._buffers:
                buffer.close()
            self._buffers = []

    def release_gpu(self) -> None:
        """After prefill: flush, stop the writer, and give back the ring, sink and write buffers.

        The layer files stay open for staging; ``length``, ``capacity`` and ``durable`` stay
        valid, so the session still describes the sequence.  Writes and ring reads fail.
        """

        self._stop_writer()
        self.ring_latent = self.ring_pe = self.ring_scale = None
        self.sink_latent = self.sink_pe = self.sink_scale = None
        self.ring_hi = -(1 << 62)  # nothing is in the ring any more
        self.gpu_tokens = 0

    def close(self) -> None:
        try:
            self._stop_writer()
        finally:
            self.files.close()

    # -------------------------------------------------------------- resume

    def reload_ring(self, length: int) -> None:
        """After a restart: the sink and the last ``ring - chunk`` slots before ``length`` back from disk."""

        self.length = self.ring_hi = int(length)
        self.durable = max(self.durable, int(length))
        lo = max(0, self.length - (self.ring - self.chunk))
        lo = lo // self.chunk * self.chunk
        first, last = lo // self.chunk, -(-self.length // self.chunk)
        if last > first:
            buffer = HostBuffer((last - first) * self._chunk_bytes, pin=False)
            try:
                for layer in range(self.num_layers):
                    self.files.read_chunks(layer, first, memoryview(buffer.array))
                    latent, scale, pe = _chunk_views(buffer, self.files.layout, self.chunk, last - first, self.kv_dtype)
                    for a, b, index in self._ring_pieces(lo, self.length):
                        rows = slice(a - lo, b - lo)
                        self.ring_latent[layer, index : index + b - a].copy_(latent[rows])
                        self.ring_pe[layer, index : index + b - a].copy_(pe[rows])
                        if scale is not None:
                            self.ring_scale[layer, index : index + b - a].copy_(scale[rows])
                    torch.cuda.current_stream(self.device).synchronize()
            finally:
                buffer.close()
        sink = min(self.sink, self.length)
        if sink:
            buffer = HostBuffer(self._chunk_bytes, pin=False)
            try:
                for layer in range(self.num_layers):
                    self.files.read_chunks(layer, 0, memoryview(buffer.array))
                    latent, scale, pe = _chunk_views(buffer, self.files.layout, self.chunk, 1, self.kv_dtype)
                    self.sink_latent[layer, :sink].copy_(latent[0:sink])
                    self.sink_pe[layer, :sink].copy_(pe[0:sink])
                    if scale is not None:
                        self.sink_scale[layer, :sink].copy_(scale[0:sink])
                    torch.cuda.current_stream(self.device).synchronize()
            finally:
                buffer.close()


# ------------------------------------------------------------------ one staged layer


class LayerStage(LatentKVCache):
    """One layer of the whole sequence for ``locate_attention``: VRAM first, pinned RAM after.

    It *is* a one-layer :class:`LatentKVCache` (layer index 0), so the unchanged locate code
    walks it as it walks a resident cache - GPU tiles in place, host tiles copied one ahead
    on a side stream - and sees the same bytes.  :meth:`fill` loads a layer from
    :class:`LayerFiles`, double-buffering O_DIRECT reads of ``read_chunks`` chunks at a time.
    """

    def __init__(self, *, length: int, gpu_tokens: int, kv_dtype: str, device, read_chunks: int = 4) -> None:
        super().__init__(
            num_layers=1, capacity=int(length), gpu_tokens=min(int(gpu_tokens), int(length)),
            kv_dtype=kv_dtype, device=device,
        )
        self.read_chunks = int(read_chunks)
        self.layer = None
        self.fill_seconds = 0.0
        self.read_seconds = 0.0

    def fill(self, files: LayerFiles, layer: int, length: int, *, buffered: bool = False) -> None:
        """Load ``layer``'s slots ``[0, length)``; ``buffered`` reads through the page cache
        (what :class:`LayerPrefetcher` filled) and drops those pages afterwards."""

        if length > self.capacity:
            raise ValueError("the stage is smaller than the sequence")
        began = time.perf_counter()
        chunk, layout = files.chunk, files.layout
        total = -(-int(length) // chunk)
        step = self.read_chunks
        buffers = [HostBuffer(step * layout["bytes"]) for _ in range(2)]
        events: list[torch.cuda.Event | None] = [None, None]
        errors: list[BaseException] = []
        ready: queue.Queue = queue.Queue()
        free: queue.Queue = queue.Queue()
        free.put(0)
        free.put(1)

        def reader() -> None:
            try:
                for first in range(0, total, step):
                    slot = free.get()
                    event = events[slot]
                    if event is not None:
                        event.synchronize()
                    count = min(step, total - first)
                    t = time.perf_counter()
                    target = memoryview(buffers[slot].array)[: count * layout["bytes"]]
                    if buffered:
                        files.read_chunks_buffered(layer, first, target)
                    else:
                        files.read_chunks(layer, first, target)
                    self.read_seconds += time.perf_counter() - t
                    ready.put((slot, first, count))
            except BaseException as error:  # noqa: BLE001
                errors.append(error)
            ready.put(None)

        thread = threading.Thread(target=reader, name="layer-stage-reader", daemon=True)
        thread.start()
        stream = torch.cuda.current_stream(self.device)
        try:
            while True:
                item = ready.get()
                if item is None:
                    break
                slot, first, count = item
                latent, scale, pe = _chunk_views(buffers[slot], layout, chunk, count, self.kv_dtype)
                lo = first * chunk
                hi = min(int(length), (first + count) * chunk)
                for where, a, b, offset in self._segments(lo, hi):
                    rows = slice(a - lo, b - lo)
                    target_latent, target_scale, target_pe = self.tier_arrays(where)
                    blocking = where != "gpu"
                    target_latent[0, offset : offset + b - a].copy_(latent[rows], non_blocking=not blocking)
                    target_pe[0, offset : offset + b - a].copy_(pe[rows], non_blocking=not blocking)
                    if scale is not None:
                        target_scale[0, offset : offset + b - a].copy_(scale[rows], non_blocking=not blocking)
                event = torch.cuda.Event()
                event.record(stream)
                events[slot] = event
                free.put(slot)
        finally:
            thread.join()
            stream.synchronize()
            for buffer in buffers:
                buffer.close()
        if buffered:
            files.drop_cached(layer)
        if errors:
            raise RuntimeError(f"reading layer {layer} failed") from errors[0]
        self.length = int(length)
        self.layer = layer
        self.fill_seconds += time.perf_counter() - began

    def tier_arrays(self, where: str):
        if where == "gpu":
            return self.gpu_latent, self.gpu_scale, self.gpu_pe
        if where == "host":
            return self.host_latent, self.host_scale, self.host_pe
        raise ValueError(f"a stage has no {where!r} tier")

    def free(self) -> None:
        """Give back the VRAM and the pinned RAM (the pinned buffer is unregistered when its last view goes)."""

        self.gpu_latent = self.gpu_pe = self.gpu_scale = None
        self.host_latent = self.host_pe = self.host_scale = None


def _chunk_views(buffer: HostBuffer, layout: dict, chunk: int, count: int, kv_dtype: str):
    """Per-array host views spanning ``count`` consecutive chunks of a read buffer.

    Chunks keep their three arrays apart, so the result is a tuple of lists of
    per-chunk views stitched by :class:`_Stitched` - slicing it by slot ranges copies
    only what is asked for.
    """

    latent_dtype = torch.float8_e4m3fn if kv_dtype == "fp8" else torch.float16
    groups = LATENT_DIM // FP8_GROUP
    latents, scales, pes = [], [], []
    for k in range(count):
        base = k * layout["bytes"]
        latents.append(buffer.view(base + layout["latent"][0], chunk * LATENT_DIM, latent_dtype, (chunk, LATENT_DIM)))
        pes.append(buffer.view(base + layout["pe"][0], chunk * ROPE_DIM, torch.float16, (chunk, ROPE_DIM)))
        if kv_dtype == "fp8":
            scales.append(buffer.view(base + layout["scale"][0], chunk * groups, torch.float32, (chunk, groups)))
    return _Stitched(latents, chunk), (_Stitched(scales, chunk) if scales else None), _Stitched(pes, chunk)


class _Stitched:
    """Row-sliceable view over per-chunk tensors; a slice inside one chunk is a view."""

    def __init__(self, parts: list[torch.Tensor], chunk: int) -> None:
        self.parts = parts
        self.chunk = chunk

    def __getitem__(self, rows: slice) -> torch.Tensor:
        start, stop = rows.start or 0, rows.stop
        first, last = start // self.chunk, (stop - 1) // self.chunk
        if first == last:
            base = first * self.chunk
            return self.parts[first][start - base : stop - base]
        pieces = []
        for k in range(first, last + 1):
            base = k * self.chunk
            pieces.append(self.parts[k][max(start, base) - base : min(stop, base + self.chunk) - base])
        if pieces[0].dtype == torch.float8_e4m3fn:
            return torch.cat([p.view(torch.uint8) for p in pieces]).view(torch.float8_e4m3fn)
        return torch.cat(pieces)


# ------------------------------------------------------------------ sharing the GPU


class GpuYield:
    """Pause between GPU steps while another process on the card is busy.

    The A2 also serves an API (``qwenjev``).  Its CPU time only moves while it answers, so a
    process whose utime+stime grows by ``ticks`` or more within ``interval`` seconds counts as
    busy; :meth:`point` then drains this process's queued work and sleeps until every watched
    process has been quiet for ``quiet`` seconds.  Watched by default: the other compute
    processes ``nvidia-smi`` lists when this one starts.
    """

    def __init__(self, pids: Sequence[int] | None = None, *, interval: float = 1.0, ticks: int = 3, quiet: float = 3.0) -> None:
        self.pids = list(pids) if pids is not None else self._other_gpu_pids()
        self.interval = float(interval)
        self.ticks = int(ticks)
        self.quiet = float(quiet)
        self.paused = 0.0
        self.pauses = 0
        self._last_check = 0.0
        self._last = self._sample()

    @staticmethod
    def _other_gpu_pids() -> list[int]:
        import subprocess

        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=20,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        own = os.getpid()
        return [int(line) for line in out.split() if line.strip().isdigit() and int(line) != own]

    def _sample(self) -> dict[int, int]:
        sample = {}
        for pid in self.pids:
            try:
                with open(f"/proc/{pid}/stat", encoding="ascii") as handle:
                    fields = handle.read().rsplit(")", 1)[1].split()
                sample[pid] = int(fields[11]) + int(fields[12])
            except (OSError, ValueError, IndexError):
                continue
        return sample

    def busy(self) -> bool:
        now = self._sample()
        moved = any(now.get(pid, 0) - self._last.get(pid, 0) >= self.ticks for pid in now)
        self._last = now
        return moved

    def point(self) -> None:
        if not self.pids:
            return
        clock = time.perf_counter()
        if clock - self._last_check < self.interval:
            return
        self._last_check = clock
        if not self.busy():
            return
        began = time.perf_counter()
        torch.cuda.synchronize()
        quiet_since = time.perf_counter()
        while time.perf_counter() - quiet_since < self.quiet:
            time.sleep(0.5)
            if self.busy():
                quiet_since = time.perf_counter()
        self.paused += time.perf_counter() - began
        self.pauses += 1
        self._last_check = time.perf_counter()
