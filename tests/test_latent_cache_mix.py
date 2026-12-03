"""data.latent_cache_mix: two small real caches, one with an episode excluded and the other drawn as often as the
excluded windows were; index mapping, weights, the trainer's weighted sampler, and the task map ranges."""
import tempfile
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_latent_cache import _cache, _Raw

from flexpi.datasets import latent_cache as lc
from flexpi.datasets import latent_cache_mix as mix
from flexpi.utils.samplers import WeightedResumableEpochSampler


class _RawEpisodes(_Raw):
    """``_cache`` lays out episodes [0, 3) and [3, n)."""

    def __init__(self, n, tag):
        super().__init__(n)
        self.tag = tag
        self.lerobot_dataset = SimpleNamespace(episode_data_index={"from": torch.tensor([0, 3]),
                                                                   "to": torch.tensor([3, n])})


def _parts(root_a, root_b):
    _cache(root_a, n=6, stride=1)        # windows 0..5: episode 0 = 0, 1, 2; episode 1 = 3, 4, 5
    _cache(root_b, n=8, stride=2)        # windows 0, 2 | 3, 5, 7
    a = lc.CachedLatentDataset(root_a, _RawEpisodes(6, "a"))
    b = lc.CachedLatentDataset(root_b, _RawEpisodes(8, "b"))
    return a, b


def test_mix_drops_excluded_episodes_and_weights_the_other_part_by_them():
    with tempfile.TemporaryDirectory() as ra, tempfile.TemporaryDirectory() as rb:
        a, b = _parts(ra, rb)
        ep = mix.window_episodes(a)
        assert ep.tolist() == [0, 0, 0, 1, 1, 1]
        kept_a = np.flatnonzero(ep != 1)
        m = mix.MixedCachedLatentDataset([a, b], ["a", "b"], [kept_a, np.arange(len(b))],
                                         [kept_a.size, len(a) - kept_a.size])
        assert len(m) == 3 + 5 and m.per_dataset_num_frames == [3, 5]
        assert m.dataset_weights == [3.0, 3.0] and m.samples_per_epoch == 6
        for i in range(len(m)):
            part, window = m.locate(i)
            ref = (a, b)[part][window]
            got = m[i]
            assert got["idx"] == ref["idx"] and torch.equal(got["cached_input_latents"], ref["cached_input_latents"])
        assert [m.locate(i) for i in range(3)] == [(0, 0), (0, 1), (0, 2)]
        assert m.tag == "a"                       # other attributes fall through to the first part's raw dataset
        with pytest.raises(IndexError):
            m.locate(len(m))


def test_the_trainers_weighted_sampler_draws_parts_by_weight_and_never_an_excluded_window():
    with tempfile.TemporaryDirectory() as ra, tempfile.TemporaryDirectory() as rb:
        a, b = _parts(ra, rb)
        kept_a = np.flatnonzero(mix.window_episodes(a) != 1)
        m = mix.MixedCachedLatentDataset([a, b], ["a", "b"], [kept_a, np.arange(len(b))], [3, 3],
                                         samples_per_epoch=20000)
        sampler = WeightedResumableEpochSampler(m.per_dataset_num_frames, m.dataset_weights, m.samples_per_epoch,
                                                seed=0, batch_size=1, num_processes=1)
        drawn = [m.locate(i) for i in sampler]
        share = Counter(p for p, _ in drawn)
        assert abs(share[0] / len(drawn) - 0.5) < 0.02
        assert {w for p, w in drawn if p == 0} == {0, 1, 2}      # episode 1 of part a never drawn
        assert {w for p, w in drawn if p == 1} == set(range(len(b)))


def test_task_names_resolve_to_the_base_sets_550_episode_blocks():
    assert mix.task_episode_ranges(["click_bell", "blocks_ranking_rgb"], 27500) == [(2750, 3299), (1100, 1649)]
    with pytest.raises(ValueError, match="describes"):
        mix.task_episode_ranges(["click_bell"], 1497)
    with pytest.raises(ValueError, match="unknown"):
        mix.task_episode_ranges(["click_bell_either"], 27500)


def test_a_part_without_windows_or_weight_is_refused():
    with tempfile.TemporaryDirectory() as ra, tempfile.TemporaryDirectory() as rb:
        a, b = _parts(ra, rb)
        with pytest.raises(ValueError):
            mix.MixedCachedLatentDataset([a, b], ["a", "b"], [np.arange(6), np.arange(0)], [6, 1])
        with pytest.raises(ValueError):
            mix.MixedCachedLatentDataset([a, b], ["a", "b"], [np.arange(6), np.arange(5)], [6, 0])


def test_uniform_mix_is_one_pass_over_the_kept_windows_with_the_trainers_epoch_sampler():
    """sampling: uniform = stock training: no weights, so the trainer takes ResumableEpochSampler; one epoch visits
    every kept window exactly once and no excluded one, even if the first part's raw dataset carries weights."""
    from flexpi.utils.samplers import ResumableEpochSampler
    with tempfile.TemporaryDirectory() as ra, tempfile.TemporaryDirectory() as rb:
        a, b = _parts(ra, rb)
        a.raw_dataset.dataset_weights = [0.2, 0.8]          # must not fall through to the mix
        kept_a = np.flatnonzero(mix.window_episodes(a) != 1)
        m = mix.MixedCachedLatentDataset([a, b], ["a", "b"], [kept_a, np.arange(len(b))])
        assert m.sampling == "uniform" and getattr(m, "dataset_weights", "unset") is None
        assert len(m) == m.samples_per_epoch == 3 + 5 and m.per_dataset_num_frames == [3, 5]
        for epoch in range(3):
            sampler = ResumableEpochSampler(m, seed=0, batch_size=1, num_processes=1)
            sampler.set_epoch(epoch)
            drawn = [m.locate(i) for i in sampler]
            assert sorted(drawn) == [(0, 0), (0, 1), (0, 2)] + [(1, w) for w in range(len(b))]
        with pytest.raises(ValueError, match="samples_per_epoch"):
            mix.MixedCachedLatentDataset([a, b], ["a", "b"], [kept_a, np.arange(len(b))], samples_per_epoch=10)


def test_mix_sampling_mode_and_uniform_refuses_weight_keys():
    from omegaconf import OmegaConf
    parts = [{"name": "base", "exclude_tasks": ["click_bell"]}, {"name": "var", "cache_dir": "x"}]
    assert mix.mix_sampling(OmegaConf.create({"parts": parts})) == "weighted"
    assert mix.mix_sampling(OmegaConf.create({"parts": parts, "sampling": "uniform", "samples_per_epoch": None})) == "uniform"
    for extra in ({"weight_like_excluded_of": "base"}, {"weight": 3}, {"weight_scale": 2.0}):
        spec = OmegaConf.create({"parts": [parts[0], dict(parts[1], **extra)], "sampling": "uniform"})
        with pytest.raises(ValueError, match="takes no weights"):
            mix.mix_sampling(spec)
    with pytest.raises(ValueError, match="takes no weights"):
        mix.mix_sampling(OmegaConf.create({"parts": parts, "sampling": "uniform", "samples_per_epoch": 100}))
    with pytest.raises(ValueError, match="expected one of"):
        mix.mix_sampling(OmegaConf.create({"parts": parts, "sampling": "balanced"}))
