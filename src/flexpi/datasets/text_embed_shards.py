"""Read-only access to a sharded umT5 text-embedding cache.

The RoboTwin 3D release ships its ~1M prompt embeddings as
``shards/shard_NNNNN.safetensors`` (``contexts`` [N, L, D] bf16, ``masks``
[N, L] bool, ``__metadata__["keys"]``) plus ``manifest.txt``: every sha256 key,
sorted, where line ``i`` is row ``i % ROWS`` of shard ``i // ROWS``. Unpacking
it into one ``.pt`` per prompt would cost ~1M inodes, so it is read in place:
one row (one prompt) per lookup.

Rows are read with ``os.pread`` from the offsets in each shard's safetensors header, not through a memory map
(``safe_open``). A map keeps every row it has served resident in the worker, charged to the job's memory cgroup,
and the shards total ~1 TB (FlexPi FM 3-epoch run 30229294, host OOM after 15.7 h, 2026-12-08). Same bytes.
"""
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch

ROWS_PER_SHARD = 2000


def _pread_exact(path, offset, nbytes, dtype, shape):
    out = np.empty(shape, dtype=dtype)
    buf, done = memoryview(out.reshape(-1).view(np.uint8)), 0
    fd = os.open(path, os.O_RDONLY)
    try:
        while done < nbytes:
            got = os.preadv(fd, [buf[done:]], offset + done)
            if got <= 0:
                raise OSError(f"{path}: short read at offset {offset} ({done} of {nbytes} bytes)")
            done += got
    finally:
        os.close(fd)
    return out


class ShardedTextEmbeds:
    def __init__(self, root):
        self.root = Path(root)
        self._keys = None       # sorted S64 array, loaded lazily (per worker)
        self._handles = {}      # shard index -> header layout and row keys (no open file, no map)

    @staticmethod
    def present(root) -> bool:
        root = Path(root)
        return (root / "manifest.txt").is_file() and (root / "shards").is_dir()

    def _index(self, key: str) -> int:
        if self._keys is None:
            self._keys = np.array((self.root / "manifest.txt").read_text().split(), dtype="S64")
        needle = key.encode()
        i = int(np.searchsorted(self._keys, needle))
        if i >= len(self._keys) or self._keys[i] != needle:
            raise KeyError(key)
        return i

    def _shard(self, s):
        if s not in self._handles:
            path = str(self.root / "shards" / f"shard_{s:05d}.safetensors")
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            meta = header.pop("__metadata__")
            ctx, msk = header["contexts"], header["masks"]
            if ctx["dtype"] != "BF16" or msk["dtype"] != "BOOL" or len(ctx["shape"]) != 3 or len(msk["shape"]) != 2:
                raise ValueError(f"{path}: expected contexts BF16 [N, L, D] and masks BOOL [N, L], got {header}")
            base = 8 + n   # safetensors data_offsets count from the end of the header
            self._handles[s] = dict(path=path, keys=json.loads(meta["keys"]),
                                    ctx_offset=base + ctx["data_offsets"][0], ctx_row=tuple(ctx["shape"][1:]),
                                    msk_offset=base + msk["data_offsets"][0], msk_row=tuple(msk["shape"][1:]))
        return self._handles[s]

    def get(self, key: str):
        """``(context [L, D], mask [L] bool)`` for a sha256 prompt key."""
        s, row = divmod(self._index(key), ROWS_PER_SHARD)
        h = self._shard(s)
        if h["keys"][row] != key:
            raise RuntimeError(f"{self.root}: manifest says {key} is shard {s} row {row}, shard has {h['keys'][row]}")
        ctx_bytes = int(np.prod(h["ctx_row"])) * 2
        msk_bytes = int(np.prod(h["msk_row"]))
        context = _pread_exact(h["path"], h["ctx_offset"] + row * ctx_bytes, ctx_bytes, np.int16, h["ctx_row"])
        mask = _pread_exact(h["path"], h["msk_offset"] + row * msk_bytes, msk_bytes, np.bool_, h["msk_row"])
        return torch.from_numpy(context).view(torch.bfloat16), torch.from_numpy(mask)
