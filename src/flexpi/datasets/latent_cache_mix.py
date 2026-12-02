"""Training from several latent caches, with whole episodes excluded (``data.latent_cache_mix``).

Opt-in: ``runtime.wrap_latent_cache`` uses it only when ``data.latent_cache_mix`` is set; without it training reads
``data.latent_cache_dir`` exactly as before. A mix is a list of parts, each a ``CachedLatentDataset`` over its own
raw dataset (which supplies the text context of its prompts):

- ``cache_dir``: the part's cache; for the first part (the base) it defaults to ``data.latent_cache_dir``.
- ``data_train``: keys set on a copy of ``data.train`` for this part's raw dataset and fingerprint check (e.g. its
  ``dataset_dirs`` and ``text_embedding_cache_dir``); none for the base. The part's cache fingerprint must equal
  ``encoder_fingerprint`` of that copy, as ``wrap_latent_cache`` requires for a single cache.
- ``exclude_tasks`` (names in ``task_episode_map.json``, the base RoboTwin set only) and ``exclude_episodes``
  (``[[first, last], ...]`` inclusive): episodes whose windows are dropped.
- weight, in window units: ``weight`` (a number), or ``weight_like_excluded_of: <part>`` (the number of windows
  excluded from that part: the part is drawn as often as those windows were), else its kept window count; times
  ``weight_scale`` (default 1).

The mix exposes ``dataset_weights``, ``per_dataset_num_frames`` and ``samples_per_epoch``, so the trainer samples
it with ``WeightedResumableEpochSampler``: each draw picks a part by weight, then a uniform kept window of it (with
replacement). ``samples_per_epoch`` defaults to the sum of the weights, which for a replacement mix is the base
cache's window count, so an epoch has the base epoch's length. Every other attribute the trainer reads comes from
the first part (its raw dataset: processor, stats). Samples are those of the parts, unchanged.
"""
import copy
import json
import logging
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .latent_cache import CachedLatentDataset, LatentCache, encoder_fingerprint, fingerprint_diff

logger = logging.getLogger(__name__)
TASK_EPISODE_MAP = Path(__file__).with_name("task_episode_map.json")


class MixedCachedLatentDataset(torch.utils.data.Dataset):
    def __init__(self, parts, names, kept, weights, samples_per_epoch=None):
        if not (len(parts) == len(names) == len(kept) == len(weights)) or not parts:
            raise ValueError("parts, names, kept and weights must be parallel and non-empty")
        self.parts, self.part_names = list(parts), list(names)
        self.kept = [np.asarray(k, dtype=np.int64) for k in kept]
        if any(k.size == 0 for k in self.kept) or any(float(w) <= 0 for w in weights):
            raise ValueError(f"every part needs kept windows and a positive weight: "
                             f"{[k.size for k in self.kept]}, {list(weights)}")
        self.per_dataset_num_frames = [int(k.size) for k in self.kept]
        self.dataset_weights = [float(w) for w in weights]
        self.samples_per_epoch = int(samples_per_epoch or round(sum(self.dataset_weights)))
        self._offsets = np.cumsum([0] + self.per_dataset_num_frames)

    def __getattr__(self, name):
        parts = self.__dict__.get("parts")
        if not parts:
            raise AttributeError(name)
        return getattr(parts[0], name)

    def __len__(self):
        return int(self._offsets[-1])

    def locate(self, i):
        """``(part, cache window)`` of mix index ``i``."""
        if not 0 <= i < len(self):
            raise IndexError(i)
        part = int(np.searchsorted(self._offsets, i, side="right") - 1)
        return part, int(self.kept[part][i - self._offsets[part]])

    def __getitem__(self, i):
        part, window = self.locate(int(i))
        return self.parts[part][window]


def window_episodes(dataset: CachedLatentDataset) -> np.ndarray:
    """Episode position (in the raw dataset's episode order) of every cached window."""
    to = np.asarray(dataset.raw_dataset.lerobot_dataset.episode_data_index["to"])
    windows = np.asarray(dataset.cache.array("windows"))
    return np.searchsorted(to, windows, side="right")


def task_episode_ranges(tasks, num_episodes):
    m = json.loads(TASK_EPISODE_MAP.read_text())
    if int(m["total_episodes"]) != int(num_episodes):
        raise ValueError(f"{TASK_EPISODE_MAP} describes {m['total_episodes']} episodes, the dataset has {num_episodes}")
    unknown = [t for t in tasks if t not in m["tasks"]]
    if unknown:
        raise ValueError(f"unknown tasks {unknown} (see {TASK_EPISODE_MAP})")
    return [(int(m["tasks"][t]["episode_start"]), int(m["tasks"][t]["episode_end"])) for t in tasks]


def _part_config(cfg, overrides):
    if not overrides:
        return cfg
    pcfg = copy.deepcopy(cfg)
    for key, value in OmegaConf.to_container(overrides, resolve=True).items():
        OmegaConf.update(pcfg, f"data.train.{key}", value, merge=False, force_add=True)
    return pcfg


def build_latent_cache_mix(cfg, train_ds) -> MixedCachedLatentDataset:
    spec = cfg.data.latent_cache_mix
    parts, names, kept, excluded, rules = [], [], [], {}, []
    for i, p in enumerate(spec.parts):
        name = str(p.get("name") or f"part{i}")
        cache_dir = p.get("cache_dir") or (cfg.data.get("latent_cache_dir") if i == 0 else None)
        if not cache_dir:
            raise ValueError(f"latent_cache_mix part {name}: no cache_dir")
        pcfg = _part_config(cfg, p.get("data_train"))
        diff = fingerprint_diff(LatentCache.open(cache_dir).manifest["fingerprint"], encoder_fingerprint(pcfg))
        if diff:
            raise ValueError(f"latent_cache_mix part {name}: {cache_dir} was built with different settings: {diff}")
        raw = train_ds if pcfg is cfg else instantiate(pcfg.data.train)
        ds = CachedLatentDataset(cache_dir, raw)
        ranges = [tuple(map(int, r)) for r in (p.get("exclude_episodes") or [])]
        if p.get("exclude_tasks"):
            n_eps = len(raw.lerobot_dataset.episode_data_index["to"])
            ranges += task_episode_ranges(list(p.exclude_tasks), n_eps)
        keep = np.ones(len(ds), dtype=bool)
        if ranges:
            ep = window_episodes(ds)
            for lo, hi in ranges:
                keep &= ~((ep >= lo) & (ep <= hi))
        parts.append(ds); names.append(name); kept.append(np.flatnonzero(keep))
        excluded[name] = int(len(ds) - keep.sum())
        rules.append(p)
        logger.info("latent_cache_mix part %s: %s, %d windows, %d excluded (%s)", name, cache_dir, len(ds),
                    excluded[name], ranges or "none")
    weights = []
    for name, p, k in zip(names, rules, kept):
        if p.get("weight_like_excluded_of") is not None:
            ref = str(p.weight_like_excluded_of)
            if ref not in excluded:
                raise ValueError(f"latent_cache_mix part {name}: weight_like_excluded_of {ref} is not a part")
            w = excluded[ref]
        elif p.get("weight") is not None:
            w = float(p.weight)
        else:
            w = int(k.size)
        weights.append(float(w) * float(p.get("weight_scale") or 1.0))
    mix = MixedCachedLatentDataset(parts, names, kept, weights, spec.get("samples_per_epoch"))
    total = sum(weights)
    logger.info("latent_cache_mix: %s; samples_per_epoch %d", ", ".join(
        f"{n} kept {k.size} weight {w:.0f} ({w / total:.1%} of draws, {w / k.size:.2f}x per window)"
        for n, k, w in zip(names, mix.kept, weights)), mix.samples_per_epoch)
    return mix
