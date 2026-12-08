"""Model-agnostic storage for caches of frozen-encoder outputs (latents, features).

A cache is a directory of large ``.npy`` arrays, memory-mapped on read, plus a
``manifest.json``. Every data array has one row per item of some *row kind*
(``manifest["arrays"][name]["rows"]``, e.g. one row per training window, or per
unique frame); ``create`` preallocates them sparse from the per-kind lengths, so
encoding can fill rows in any order and resume. ``done.npy`` ``[num_windows]``
marks flushed windows. Index arrays (``INDEX_ARRAYS`` of a subclass) are small
and written in full at creation.

Tensors are stored in numpy dtypes; bf16 as its int16 bit pattern (numpy has no
bfloat16), cast back on read, optionally to the dtype the encoder produced
(``source_dtype``). The model-specific layout (which arrays, row plans, how a
sample is assembled) lives in the model integration, e.g. FlexPi's
``flexpi.datasets.latent_cache.LatentCache``.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

NP_DTYPES = {torch.bfloat16: np.int16, torch.float32: np.float32, torch.bool: np.bool_,
             torch.int64: np.int64, torch.int32: np.int32, torch.float16: np.float16}


def fingerprint_diff(a, b, prefix=""):
    """Dotted paths at which two fingerprints differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += fingerprint_diff(a.get(k), b.get(k), f"{prefix}{k}.")
        return out
    return [] if a == b else [prefix.rstrip(".")]


def select_windows(episode_from, episode_to, stride):
    """Window starts at every ``stride``-th frame of each episode (all frames at 1)."""
    return np.concatenate([np.arange(a, b, stride, dtype=np.int64)
                           for a, b in zip(np.asarray(episode_from), np.asarray(episode_to))])


def to_numpy(t: torch.Tensor) -> np.ndarray:
    t = t.detach().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy()
    return t.numpy()


def from_numpy(a: np.ndarray, dtype: str, source_dtype: str = None) -> torch.Tensor:
    t = torch.from_numpy(np.array(a))   # copy out of the read-only memmap
    if dtype == "bfloat16":
        t = t.view(torch.bfloat16)
    return t if source_dtype in (None, dtype) else t.to(getattr(torch, source_dtype))


def load(spec, a) -> torch.Tensor:
    return from_numpy(a, spec["dtype"], spec.get("source_dtype"))


class RowReader:
    """Read-only rows of a C-ordered ``.npy`` array, each read with ``os.pread`` into a fresh buffer.

    Use it for the large data arrays on the training path instead of the memmap. A memmap keeps every page it has
    touched mapped and resident in the reading process; on the GPU nodes those pages are charged to the job's memory
    cgroup, and a persistent DataLoader worker touches the whole cache over an epoch. Reading a row and dropping it
    with the sample leaves nothing behind (FlexPi FM 3-epoch run 30229294, host OOM after 15.7 h, 2026-12-08).
    The bytes are identical to the memmap's row.
    """

    def __init__(self, path):
        self.path = str(path)
        header = np.load(self.path, mmap_mode="r")   # maps without touching data pages
        if header.ndim == 0 or not header.flags.c_contiguous:
            raise ValueError(f"{self.path}: RowReader needs a C-ordered array with a row axis")
        self.shape, self.dtype, self.offset = tuple(header.shape), header.dtype, int(header.offset)
        del header
        self.row_shape = self.shape[1:]
        self.row_nbytes = int(np.prod(self.row_shape, dtype=np.int64)) * self.dtype.itemsize
        self._fd = None

    def __len__(self):
        return self.shape[0]

    def __getstate__(self):   # a descriptor does not survive pickling (spawned workers reopen it)
        return {**self.__dict__, "_fd": None}

    def __getitem__(self, i):
        i = int(i)
        if i < 0:
            i += self.shape[0]
        if not 0 <= i < self.shape[0]:
            raise IndexError(f"row {i} out of range for {self.path} with {self.shape[0]} rows")
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)   # pread ignores the file position: safe across fork
        out = np.empty(self.row_shape, dtype=self.dtype)
        buf, done, start = memoryview(out.reshape(-1).view(np.uint8)), 0, self.offset + i * self.row_nbytes
        while done < self.row_nbytes:
            got = os.preadv(self._fd, [buf[done:]], start + done)
            if got <= 0:
                raise OSError(f"{self.path}: short read at row {i} ({done} of {self.row_nbytes} bytes)")
            done += got
        return out


class ArrayStore:
    """Array store. ``create`` preallocates (sparse), ``open`` memory-maps.

    Subclasses set ``VERSION`` (checked on open; None skips the check) and
    ``INDEX_ARRAYS`` (names saved in full by ``create``).
    """
    VERSION = None
    INDEX_ARRAYS = ()

    def __init__(self, root, manifest):
        self.root, self.manifest, self._arrays = Path(root), manifest, {}

    @classmethod
    def create(cls, root, manifest, index, lengths):
        """``index`` holds the ``INDEX_ARRAYS``; ``lengths`` maps each row kind to its row count."""
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        for name, spec in manifest["arrays"].items():
            np.lib.format.open_memmap(root / f"{name}.npy", mode="w+", dtype=np.dtype(spec["np_dtype"]),
                                      shape=(lengths[spec["rows"]], *spec["shape"])).flush()
        for name in cls.INDEX_ARRAYS:
            np.save(root / f"{name}.npy", index[name])
        np.lib.format.open_memmap(root / "done.npy", mode="w+", dtype=np.uint8,
                                  shape=(manifest["num_windows"],)).flush()
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return cls(root, manifest)

    @classmethod
    def open(cls, root):
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text())
        if cls.VERSION is not None and manifest.get("version") != cls.VERSION:
            raise ValueError(f"{root}: cache version {manifest.get('version')} != {cls.VERSION}")
        return cls(root, manifest)

    def array(self, name, mode="r"):
        key = (name, mode)
        if key not in self._arrays:
            self._arrays[key] = np.load(self.root / f"{name}.npy", mmap_mode=mode)
        return self._arrays[key]

    def rows(self, name):
        """Read-only row access to a data array without a memory map (``RowReader``); for the training path."""
        key = (name, "rows")
        if key not in self._arrays:
            self._arrays[key] = RowReader(self.root / f"{name}.npy")
        return self._arrays[key]

    def done(self, mode="r"):
        return self.array("done", mode)
