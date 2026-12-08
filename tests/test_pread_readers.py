"""The pread readers return exactly what the memory-mapped readers returned (FM 3-epoch host OOM, 2026-12-08)."""
import json
import pickle

import numpy as np
import pytest
import torch

from flowmap_core.latent_store import RowReader


@pytest.mark.parametrize("dtype,shape", [(np.int16, (7, 3, 5)), (np.float32, (5, 4)), (np.bool_, (6, 9)),
                                         (np.int64, (8,)), ("S16", (4,))])
def test_row_reader_matches_memmap(tmp_path, dtype, shape):
    rng = np.random.default_rng(0)
    if dtype == "S16":
        a = np.array([f"prompt {i}".encode() for i in range(shape[0])], dtype=dtype)
    elif dtype == np.bool_:
        a = rng.random(shape) > 0.5
    else:
        a = (rng.standard_normal(shape) * 1000).astype(dtype)
    path = tmp_path / "a.npy"
    np.save(path, a)
    reader, mm = RowReader(path), np.load(path, mmap_mode="r")
    assert len(reader) == shape[0]
    for i in [0, shape[0] - 1, 2, -1]:
        row = reader[i]
        assert row.dtype == mm.dtype and row.shape == mm[i].shape
        assert np.array_equal(row, mm[i])
        assert row.flags.writeable and row.flags.c_contiguous
    with pytest.raises(IndexError):
        reader[shape[0]]
    clone = pickle.loads(pickle.dumps(reader))   # spawned DataLoader workers
    assert np.array_equal(clone[1], mm[1])


def test_row_reader_keeps_nothing_mapped(tmp_path):
    path = tmp_path / "big.npy"
    np.save(path, np.arange(64 * 1024, dtype=np.int64).reshape(64, 1024))
    reader = RowReader(path)
    reader[3]
    maps = open("/proc/self/maps").read()
    assert str(path) not in maps


def test_sharded_text_embeds_pread_matches_safetensors(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    from safetensors import safe_open

    from flexpi.datasets import text_embed_shards as tes

    rows, length, dim = tes.ROWS_PER_SHARD, 4, 3
    keys = [f"{i:064x}" for i in range(rows + 5)]   # sorted hex keys: two shards
    (tmp_path / "shards").mkdir()
    gen = torch.Generator().manual_seed(0)
    for s in range(2):
        part = keys[s * rows:(s + 1) * rows]
        safetensors.save_file({"contexts": torch.randn(len(part), length, dim, generator=gen).to(torch.bfloat16),
                               "masks": torch.rand(len(part), length, generator=gen) > 0.5},
                              str(tmp_path / "shards" / f"shard_{s:05d}.safetensors"),
                              metadata={"keys": json.dumps(part)})
    (tmp_path / "manifest.txt").write_text("\n".join(keys) + "\n")
    shards = tes.ShardedTextEmbeds(tmp_path)
    for k in [0, 1, rows - 1, rows, rows + 4]:
        context, mask = shards.get(keys[k])
        with safe_open(str(tmp_path / "shards" / f"shard_{k // rows:05d}.safetensors"), framework="pt") as f:
            ref_c = f.get_slice("contexts")[k % rows:k % rows + 1][0]
            ref_m = f.get_slice("masks")[k % rows:k % rows + 1][0].bool()
        assert context.dtype == torch.bfloat16 and context.shape == (length, dim)
        assert torch.equal(context.view(torch.int16), ref_c.view(torch.int16))
        assert mask.dtype == torch.bool and torch.equal(mask, ref_m)
    with pytest.raises(KeyError):
        shards.get("f" * 64)
