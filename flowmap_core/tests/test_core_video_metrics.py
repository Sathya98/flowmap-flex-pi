"""flowmap_core.video_metrics: distances, clip positions, pooling, horizon bins and the frame metrics on synthetic
data with stub detectors (no weights). The real networks are checked on a GPU by
flowmap-flex-pi/scripts/check_video_metrics.py."""
import importlib.util

import numpy as np
import pytest

from flowmap_core import video_metrics as vm


class StubDetectors(vm.Detectors):
    """Frame features: 6 pixel values; clip features: the mean of 4 pixel values over the clip's frames."""

    def __init__(self):
        self.inception = self.i3d = True

    def frame_features(self, frames):
        return frames.reshape(len(frames), -1)[:, :6].astype(np.float32)

    def clip_features(self, frames, starts, length, step):
        clips = [vm.clip_frames(frames, s, length, step).reshape(length, -1)[:, :4].mean(0) for s in starts]
        return np.asarray(clips, dtype=np.float32).reshape(len(starts), 4)


def test_frechet_distance_closed_form_and_equal_size_variant():
    rng = np.random.default_rng(0)
    mu1, mu2, d1, d2 = rng.normal(size=5), rng.normal(size=5), rng.uniform(0.5, 2, 5), rng.uniform(0.5, 2, 5)
    closed = ((mu1 - mu2) ** 2).sum() + (d1 + d2 - 2 * np.sqrt(d1 * d2)).sum()
    assert vm.frechet_distance(mu1, np.diag(d1), mu2, np.diag(d2)) == pytest.approx(closed, rel=1e-9)
    a = rng.normal(size=(300, 16))
    b = rng.normal(size=(300, 16)) @ rng.normal(size=(16, 16)) * 0.3 + 0.5
    assert vm.feature_distance(a, a) == pytest.approx(0, abs=1e-6)
    assert vm.frechet_equal_size(a, b) == pytest.approx(vm.feature_distance(a, b), rel=1e-6)
    with pytest.raises(ValueError):
        vm.frechet_equal_size(a, b[:100])
    if importlib.util.find_spec("pytorch_fid") is not None:
        from pytorch_fid.fid_score import calculate_frechet_distance

        c = rng.normal(size=(250, 16)) + 0.2
        reference = calculate_frechet_distance(a.mean(0), np.cov(a, rowvar=False), c.mean(0), np.cov(c, rowvar=False))
        assert vm.feature_distance(a, c) == pytest.approx(reference, rel=1e-9)


def test_kernel_distance_is_the_unbiased_polynomial_mmd():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(7, 3)), rng.normal(size=(5, 3)) + 0.4
    k = lambda x, y: (x @ y / 3 + 1) ** 3  # noqa: E731
    brute = (sum(k(a[i], a[j]) for i in range(7) for j in range(7) if i != j) / 42
             + sum(k(b[i], b[j]) for i in range(5) for j in range(5) if i != j) / 20
             - 2 * sum(k(x, y) for x in a for y in b) / 35)
    assert vm.kernel_distance(a, b) == pytest.approx(brute, rel=1e-12)
    same = [vm.kernel_distance(rng.normal(size=(20, 3)), rng.normal(size=(30, 3))) for _ in range(400)]
    assert abs(np.mean(same)) < 3 * np.std(same) / np.sqrt(len(same))  # unbiased: zero on average at small N
    assert vm.kernel_distance(rng.normal(size=(200, 3)), rng.normal(size=(200, 3)) + 1) > 10 * np.std(same)


def test_blocked_kernel_distance_leaves_out_same_episode_pairs():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(6, 3)), rng.normal(size=(6, 3)) + 0.4
    g = np.array([0, 0, 1, 1, 2, 2])
    k = lambda x, y: (x @ y / 3 + 1) ** 3  # noqa: E731
    pairs = lambda x, y: [k(x[i], y[j]) for i in range(6) for j in range(6) if g[i] != g[j]]  # noqa: E731
    brute = np.mean(pairs(a, a)) + np.mean(pairs(b, b)) - 2 * np.mean(pairs(a, b))
    assert vm.kernel_distance_blocked(a, b, g, g) == pytest.approx(brute, rel=1e-12)
    episodes, frames = 30, 8
    groups = np.repeat(np.arange(episodes), frames)
    plain, blocked = [], []
    for _ in range(200):
        truth = rng.normal(size=(episodes, 1, 3)) + 0.3 * rng.normal(size=(episodes, frames, 3))
        rollout = truth + 0.1 * rng.normal(size=truth.shape)
        x, y = rollout.reshape(-1, 3), truth.reshape(-1, 3)
        plain.append(vm.kernel_distance(x, y))
        blocked.append(vm.kernel_distance_blocked(x, y, groups, groups))
    assert np.mean(plain) < -5 * np.std(plain) / np.sqrt(len(plain))
    assert abs(np.mean(blocked)) < 3 * np.std(blocked) / np.sqrt(len(blocked))


def test_clip_positions():
    assert vm.clip_starts(15, 16, 1, 16) == [] and vm.clip_starts(16, 16, 1, 16) == [0]
    assert vm.clip_starts(47, 16, 1, 16) == [0, 16]
    assert vm.clip_starts(60, 16, 4, 16) == [] and vm.clip_starts(61, 16, 4, 16) == [0]
    assert vm.clip_starts(93, 16, 4, 16) == [0, 16, 32]
    frames = np.arange(100, dtype=np.uint8)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)
    assert vm.clip_frames(frames, 16, 16, 4)[:, 0, 0, 0].tolist() == list(range(16, 77, 4))


def test_pooling_cuts_the_truth_to_the_rollout_and_reports_kid():
    rng = np.random.default_rng(1)
    det = StubDetectors()
    episodes = [rng.integers(0, 256, (n, 4, 4, 3), dtype=np.uint8) for n in (120, 97, 150)]
    truth = [det.features(e) for e in episodes]
    gen = [det.features(e[:80]) for e in episodes]
    for g, t in zip(gen, truth):
        cut = vm.truncate(t, 80)
        assert set(cut) == set(g) and all(np.array_equal(cut[k], g[k]) for k in g)
    out = vm.pooled_distances(list(zip(gen, truth)), kid=True)
    assert out["fid"] == pytest.approx(0, abs=1e-3) and out["fid_frames"] == 240
    assert out["fid_1-48_frames"] == 144 and out["fid_49+_frames"] == 96
    assert out["fvd16"] == pytest.approx(0, abs=1e-3) and out["fvd16_clips"] == 3 * 5
    assert out["fvd16x4"] == pytest.approx(0, abs=1e-3) and out["fvd16x4_clips"] == 3 * 2
    assert out["kid"] == pytest.approx(0, abs=1e-9) and out["kvd16"] == pytest.approx(0, abs=1e-9)
    moved = [{k: v + 1.5 if not k.endswith("_starts") else v for k, v in g.items()} for g in gen]
    out = vm.pooled_distances(list(zip(moved, truth)))
    assert out["fid"] == pytest.approx(6 * 1.5**2, rel=1e-5) and out["fvd16"] == pytest.approx(4 * 1.5**2, rel=1e-5)
    gen[0]["fvd16_starts"] = gen[0]["fvd16_starts"] + 1
    with pytest.raises(ValueError, match="different frames"):
        vm.pooled_distances(list(zip(gen, truth)))


def test_horizon_bins_and_pixel_bins():
    rng = np.random.default_rng(2)
    det = StubDetectors()
    lengths = {"a": 100, "b": 70, "c": 100}
    truth = {k: det.features(rng.integers(0, 256, (n, 4, 4, 3), dtype=np.uint8)) for k, n in lengths.items()}
    gen = {k: {kk: (v + 1.0 if not kk.endswith("_starts") else v) for kk, v in t.items()} for k, t in truth.items()}
    bins = vm.horizon_bins(gen, truth, bin_size=32, min_episodes=2)
    assert [b["first"] for b in bins] == [1, 33, 65] and [b["episodes"] for b in bins] == [3, 3, 2]
    assert all(b["fid"] == pytest.approx(6 * 1.0, rel=1e-4) for b in bins)   # equal covariances: the squared shift
    assert all(b["kid_x1000"] > 0 for b in bins) and all("kvd" in b for b in bins)
    scores = {k: {"psnr": [float(i) for i in range(n)], "ssim": [0.5] * n, "lpips": [0.1] * n} for k, n in lengths.items()}
    vm.pixel_bins(scores, bins)
    assert bins[0]["psnr"] == pytest.approx(np.mean(range(32))) and bins[2]["ssim"] == 0.5
    assert bins[2]["psnr"] == pytest.approx(np.mean(range(64, 96)))   # only a and c reach the third bin


def test_frame_metrics_without_networks():
    rng = np.random.default_rng(3)
    gt = rng.integers(0, 256, (5, 32, 32, 3), dtype=np.uint8)
    noisy = np.clip(gt.astype(np.int16) + rng.integers(-10, 11, gt.shape), 0, 255).astype(np.uint8)
    assert vm.psnr(gt, gt) == [100.0] * 5
    assert all(20 < p < 40 for p in vm.psnr(noisy, gt))
    pytest.importorskip("skimage")
    m = vm.FrameMetrics("cpu", ssim=True, lpips=False)
    out = m(noisy, gt)
    assert set(out) == {"psnr", "ssim"} and len(out["ssim"]) == 5 and all(0.3 < s < 1 for s in out["ssim"])
    assert m(gt, gt)["ssim"] == pytest.approx([1.0] * 5)
    with pytest.raises(ValueError):
        m(noisy[:3], gt)


def test_save_load_roundtrip(tmp_path):
    f = {"fid": np.ones((3, 6), np.float32), "fvd16": np.zeros((1, 4), np.float32), "fvd16_starts": np.array([0])}
    vm.save(tmp_path / "x" / "e.npz", f)
    back = vm.load(tmp_path / "x" / "e.npz")
    assert set(back) == set(f) and all(np.array_equal(back[k], f[k]) for k in f)
    assert not list((tmp_path / "x").glob("*.tmp*"))
