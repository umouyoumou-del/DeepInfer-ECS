"""Read Ling-3.0 safetensors checkpoints (BF16 or the compressed-tensors int4 release) without loading them whole."""

from __future__ import annotations

import json
import os
from typing import Iterable

import torch
from safetensors import safe_open


class CheckpointReader:
    """name -> tensor for a sharded safetensors directory (``model.safetensors.index.json``).

    Shards are opened lazily and kept open (safetensors memory-maps them), so random access is cheap and the
    process only holds the pages it touches.
    """

    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8") as fh:
            self.weight_map: dict[str, str] = json.load(fh)["weight_map"]
        self._open: dict[str, object] = {}

    def __contains__(self, name: str) -> bool:
        return name in self.weight_map

    def names(self) -> Iterable[str]:
        return self.weight_map.keys()

    def _file(self, fname: str):
        f = self._open.get(fname)
        if f is None:
            f = safe_open(os.path.join(self.path, fname), framework="pt", device="cpu")
            self._open[fname] = f
        return f

    def get(self, name: str) -> torch.Tensor:
        try:
            fname = self.weight_map[name]
        except KeyError:
            raise KeyError(f"{name} not in {self.path}") from None
        return self._file(fname).get_tensor(name)

    __getitem__ = get

    def release(self) -> None:
        """Close the memory maps and ask the kernel to drop the shards' page cache.

        Page cache counts against a container's memory limit; after a bulk load (experts copied into their
        own buffers) the cached checkpoint pages only crowd out everything else.  Later ``get`` calls reopen
        the shard lazily."""
        self._open.clear()
        if not hasattr(os, "posix_fadvise"):
            return
        for fname in set(self.weight_map.values()):
            try:
                fd = os.open(os.path.join(self.path, fname), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

    def shard_of(self, name: str) -> str:
        return self.weight_map[name]

    def by_shard(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for n, f in self.weight_map.items():
            out.setdefault(f, []).append(n)
        return out


def load_expert_store(store, reader: CheckpointReader, layers: Iterable[int], log=print):
    """Fill an :class:`~deepinfer.ling3.lora_train.ExpertStore` from the int4 checkpoint, one layer at a time."""
    import time
    t0 = time.time()
    total = 0
    for i in layers:
        store.add_layer(i, reader.get)
        total += sum(t.numel() * t.element_size() for t in store.host[i])
        log(f"[experts] layer {i}: {total / 2**30:.1f} GiB in host memory ({time.time() - t0:.0f} s)")
        if (i + 1) % 8 == 0:
            reader.release()                   # keep the checkpoint's page cache from piling up
    reader.release()
    return total
