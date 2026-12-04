"""Real-data check of ``data.latent_cache_mix`` (CPU; no model): compose a training config with and without the
mix, build the training dataset as ``runtime.run_training`` does, and report the old path's dataset (unchanged:
the base cache, its full length), each part of the mix (windows, excluded, weight, share), that the excluded base
episodes are exactly the named tasks' blocks (and one prompt from each), one sample per part (keys, shapes, dtypes
must agree), and the part shares of the trainer's sampler over the first draws. For a ``sampling: uniform`` mix
(stock training) the sampler is ResumableEpochSampler, and one epoch must cover every kept window exactly once.

    python scripts/check_latent_cache_mix.py [--config-name flowmap_robotwin_study] [--mix robotwin_bimodal_replace]
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from flexpi.datasets import latent_cache_mix as lcm
from flexpi.runtime import build_datasets, wrap_latent_cache
from flexpi.utils.samplers import ResumableEpochSampler, WeightedResumableEpochSampler

REPO = Path(__file__).resolve().parents[1]


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            yield from _diff(a.get(k), b.get(k), f"{path}.{k}")
    elif a != b:
        yield path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-name", default="flowmap_robotwin_study")
    ap.add_argument("--mix", default="robotwin_bimodal_replace")
    ap.add_argument("--draws", type=int, default=50000)
    args = ap.parse_args()
    os.chdir(REPO)
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
        old = compose(args.config_name)
        new = compose(args.config_name, overrides=[f"+data/latent_cache_mix={args.mix}"])
    changed = list(_diff(OmegaConf.to_container(old), OmegaConf.to_container(new)))
    print("config keys the mix changes:", changed)
    assert all(p.startswith(".data.latent_cache_mix") for p in changed), changed

    train_ds, val_ds = build_datasets(old.data)
    ds_old, _ = wrap_latent_cache(old, train_ds, val_ds)
    print(f"old path: {type(ds_old).__name__} over {old.data.latent_cache_dir}, {len(ds_old)} windows, "
          f"dataset_weights={getattr(ds_old, 'dataset_weights', None)}")
    m, _ = wrap_latent_cache(new, train_ds, val_ds)
    uniform = m.dataset_weights is None
    if uniform:
        for name, part, kept in zip(m.part_names, m.parts, m.kept):
            print(f"part {name}: {len(part)} windows, kept {kept.size} = {kept.size / len(m):.2%} of draws, "
                  f"1 draw per window per epoch")
        print(f"sampling uniform: one pass per epoch over {len(m)} windows (old epoch {len(ds_old)})")
    else:
        total = sum(m.dataset_weights)
        for name, part, kept, w in zip(m.part_names, m.parts, m.kept, m.dataset_weights):
            print(f"part {name}: {len(part)} windows, kept {kept.size}, weight {w:.0f} = {w / total:.2%} of draws, "
                  f"{w / kept.size:.2f} draws per window per epoch")
        print(f"samples_per_epoch {m.samples_per_epoch} (old epoch {len(ds_old)})")

    base = m.parts[0]
    ep = lcm.window_episodes(base)
    dropped = sorted(set(ep[np.setdiff1d(np.arange(len(base)), m.kept[0])].tolist()))
    spec = new.data.latent_cache_mix.parts[0]
    ranges = lcm.task_episode_ranges(list(spec.exclude_tasks), len(base.raw_dataset.lerobot_dataset.episode_data_index["to"]))
    expected = sorted({e for lo, hi in ranges for e in range(lo, hi + 1)})
    print(f"excluded base episodes: {len(dropped)} (expected {len(expected)}); equal: {dropped == expected}")
    for task, (lo, _) in zip(spec.exclude_tasks, ranges):
        w = int(np.flatnonzero(ep == lo)[0])
        print(f"  {task:22s} episode {lo}: {bytes(base.cache.array('prompt')[w]).decode()!r}")

    for i in range(1, len(m.parts)):   # variant parts: which tasks their exclude_episodes drop (bimodal sidecar)
        pspec = new.data.latent_cache_mix.parts[i]
        dirs = (pspec.get("data_train") or {}).get("dataset_dirs") or []
        side = Path(dirs[0]) / "meta" / "episode_branches.jsonl" if dirs else None
        if not pspec.get("exclude_episodes") or side is None or not side.exists():
            continue
        task_of = {r["episode_index"]: r["task"] for r in map(json.loads, side.open())}
        pep = lcm.window_episodes(m.parts[i])
        gone = set(pep[np.setdiff1d(np.arange(len(m.parts[i])), m.kept[i])].tolist())
        kept_tasks = Counter(task_of[e] for e in set(pep[m.kept[i]].tolist()))
        print(f"part {m.part_names[i]}: excluded {len(gone)} episodes, tasks {dict(Counter(task_of[e] for e in gone))}; "
              f"kept {sum(kept_tasks.values())} episodes of {len(kept_tasks)} tasks: {dict(sorted(kept_tasks.items()))}")

    samples = [m.parts[i][int(m.kept[i][0])] for i in range(len(m.parts))]
    for key in samples[0]:
        vals = [s.get(key) for s in samples]
        shapes = [tuple(v.shape) if isinstance(v, torch.Tensor) else type(v).__name__ for v in vals]
        dtypes = [str(v.dtype) if isinstance(v, torch.Tensor) else "" for v in vals]
        ok = len(set(map(str, shapes))) == 1 and len(set(dtypes)) == 1
        print(f"  {key:26s} {shapes} {dtypes}" + ("" if ok else "   <-- MISMATCH"))
    print("bimodal sample prompt:", samples[1]["prompt"][:120])

    if uniform:
        epoch = list(ResumableEpochSampler(m, seed=42, batch_size=1, num_processes=1))
        print(f"one epoch of the trainer's sampler covers every kept window exactly once: "
              f"{sorted(epoch) == list(range(len(m)))}")
        counts = Counter(m.locate(i)[0] for i in epoch[:args.draws])
    else:
        sampler = WeightedResumableEpochSampler(m.per_dataset_num_frames, m.dataset_weights, args.draws, seed=42,
                                                batch_size=1, num_processes=1)
        counts = Counter(m.locate(i)[0] for i in sampler)
    print("sampler draws by part:", {m.part_names[p]: f"{n / args.draws:.2%}" for p, n in sorted(counts.items())})


if __name__ == "__main__":
    main()
