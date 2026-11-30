"""Video and frame metrics for world(-action) model evaluations, shared across the repos.

Ported from the diffsynth WM eval (``fm-diffsynth-studio/diffsynth/wm/video_metrics.py`` and the ``Metrics`` class of
``scripts/eval_wm_rollout_robotwin.py``, 2026-10/11) so FlexPi, FLUX 3 Action and the WM score videos the same way.
Everything takes uint8 RGB frames ``[N, H, W, 3]``; detectors run on one device.

Frame metrics (``FrameMetrics``): PSNR (255 peak, per frame), SSIM (scikit-image ``structural_similarity``,
``channel_axis=2, data_range=255``), LPIPS (``lpips`` 0.1.4, AlexNet, inputs in [-1, 1]).

Distribution metrics (``Detectors`` + the distances):
- FID: Inception-v3 pool3 features (2048) of single frames, pytorch-fid's TF-ported weights
  (``pt_inception-2015-12-05``), uint8 frames -> [0, 1] -> bilinear 299x299 and [-1, 1] inside the network
  (``resize_input``, ``normalize_input``): the same features as ``python -m pytorch_fid`` on PNGs of the frames.
- FVD: the Kinetics-400 I3D in TorchScript from StyleGAN-V (Skorokhodov et al. 2022; a port of the TF-Hub I3D of
  the original FVD), the 400 logits before the softmax, called as StyleGAN-V calls it: ``[B, 3, T, H, W]`` in 0-255,
  ``rescale=True, resize=True, return_features=True`` (x/255*2-1, bilinear 224x224 per frame).
- Frechet distance as pytorch-fid's ``calculate_frechet_distance`` (the trace of the matrix square root from a
  symmetric eigendecomposition: ``frechet_distance``), with ``np.cov``'s unbiased covariance (StyleGAN-V divides by
  N: a relative difference of 1/N). ``frechet_equal_size`` is the same number from an N x N Gram matrix, faster when
  both sets have the same N of a few thousand.
- KID / KVD (``kernel_distance``): the unbiased polynomial-kernel MMD^2, comparable across sample sizes;
  ``kernel_distance_blocked`` leaves out every pair from the same group (episode, clip), the estimator to use when a
  rollout is scored against its own episode's truth or when consecutive frames of one episode are pooled.

Clips (``CLIPS``): 16 frames, every frame (``fvd16``) or every 4th (``fvd16x4``), a new clip every 16 predicted
frames; positions are counted from the first predicted frame, so a model's clips and the ground truth's are the same
frames. Rollouts shorter than 16 predicted frames have no FVD clip (FlexPi's 9-frame chunks: FID/KID only).

Weights live in ``WEIGHTS`` (``$FLOWMAP_METRIC_WEIGHTS`` or ``faster-wams/tools/metric_weights``; downloaded once,
sha256-checked at load, ``tools/metric_weights/README.md`` lists the sources): ``hub/checkpoints/pt_inception-...pth``
(pytorch-fid), ``hub/checkpoints/alexnet-owt-...pth`` (torchvision's AlexNet that LPIPS loads through torch.hub) and
``i3d/i3d_torchscript.pt`` (StyleGAN-V). The hub folder is a torch hub cache: compute nodes download nothing.

Optional dependencies (``pip install flowmap-core[metrics]``): ``lpips``, ``pytorch-fid``, ``scikit-image``; numpy.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import os
import socket
from pathlib import Path

import numpy as np
import torch

WEIGHTS = Path(os.environ.get("FLOWMAP_METRIC_WEIGHTS", "/gpfs/work2/0/prjs2280/faster-wams/tools/metric_weights"))
INCEPTION = ("hub/checkpoints/pt_inception-2015-12-05-6726825d.pth",
             "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2")
ALEXNET = ("hub/checkpoints/alexnet-owt-7be5be79.pth",
           "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02")
I3D = ("i3d/i3d_torchscript.pt", "bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2")
CLIPS = {"fvd16": (16, 1, 16), "fvd16x4": (16, 4, 16)}  # name: (frames per clip, frame step, hop between starts)
FID_BANDS = {"1-48": (1, 48), "49+": (49, None)}  # predicted frame numbers (1 = the first predicted frame)
PIXEL_KEYS = ("psnr", "ssim", "lpips")


# ---------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(weights: Path, entry: tuple[str, str]) -> Path:
    path = Path(weights) / entry[0]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing (see flowmap_core/video_metrics.py and tools/metric_weights/README.md)")
    if sha256(path) != entry[1]:
        raise RuntimeError(f"{path}: sha256 differs from {entry[1]}")
    return path


@contextlib.contextmanager
def hub_dir(weights: Path):
    """torch.hub pointed at the shared weights folder while a pretrained network is built."""
    previous = torch.hub.get_dir()
    torch.hub.set_dir(str(Path(weights) / "hub"))
    try:
        yield
    finally:
        torch.hub.set_dir(previous)


# ---------------------------------------------------------------------------------------------
# Frame metrics: PSNR, SSIM, LPIPS
# ---------------------------------------------------------------------------------------------

def psnr(gen: np.ndarray, gt: np.ndarray) -> list[float]:
    """Per frame, 255 peak; 100 for identical frames."""
    mse = ((gen.astype(np.float64) - gt.astype(np.float64)) ** 2).reshape(len(gen), -1).mean(1)
    return [float(10 * math.log10(255 ** 2 / m)) if m > 0 else 100.0 for m in mse]


class FrameMetrics:
    """``metrics(gen, gt)`` -> ``{"psnr": [...], "ssim": [...], "lpips": [...]}`` per frame of two aligned uint8
    videos ``[N, H, W, 3]``. ``ssim`` / ``lpips`` False skips that metric (and its import)."""

    def __init__(self, device, ssim: bool = True, lpips: bool = True, weights: Path = WEIGHTS, batch: int = 32):
        self.device, self.batch = device, batch
        self.ssim = self.lpips = None
        if ssim:
            from skimage.metrics import structural_similarity

            self.ssim = lambda a, b: float(structural_similarity(a, b, channel_axis=2, data_range=255))
        if lpips:
            import lpips as lpips_lib

            checked(weights, ALEXNET)
            with hub_dir(weights):
                self.lpips = lpips_lib.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, gen: np.ndarray, gt: np.ndarray) -> dict:
        if gen.shape != gt.shape:
            raise ValueError(f"frame shapes differ: {gen.shape} vs {gt.shape}")
        out = {"psnr": psnr(gen, gt)}
        if self.ssim is not None:
            out["ssim"] = [self.ssim(a, b) for a, b in zip(gen, gt)]
        if self.lpips is not None:
            values = []
            for lo in range(0, len(gen), self.batch):
                a = torch.from_numpy(np.ascontiguousarray(gen[lo:lo + self.batch])).permute(0, 3, 1, 2).float().to(self.device) / 127.5 - 1
                b = torch.from_numpy(np.ascontiguousarray(gt[lo:lo + self.batch])).permute(0, 3, 1, 2).float().to(self.device) / 127.5 - 1
                values += self.lpips(a, b).flatten().tolist()
            out["lpips"] = values
        return out

    def means(self, gen: np.ndarray, gt: np.ndarray) -> dict:
        return {k: float(np.mean(v)) for k, v in self(gen, gt).items()}


# ---------------------------------------------------------------------------------------------
# Distances between feature sets
# ---------------------------------------------------------------------------------------------

def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray) -> float:
    """``|mu1 - mu2|^2 + tr(sigma1) + tr(sigma2) - 2 tr sqrt(sigma1 sigma2)``, pytorch-fid's
    calculate_frechet_distance, with the last trace from the eigenvalues of the symmetric ``r sigma2 r``,
    ``r = sqrt(sigma1)`` (similar to ``sigma1 sigma2``: the same eigenvalues). Equal to pytorch-fid's ``sqrtm`` of the
    product (1.7e-15 relative at 2048 dimensions), but real and defined when a covariance is singular (fewer samples
    than dimensions, where ``sqrtm`` needs an eps offset and can turn complex), and fast: float64 on the GPU when there
    is one (``sqrtm`` takes minutes per 2048-dimensional pair on a CPU)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mu1, mu2, sigma1, sigma2 = (torch.as_tensor(np.asarray(x, dtype=np.float64), device=device)
                                for x in (np.atleast_1d(mu1), np.atleast_1d(mu2),
                                          np.atleast_2d(sigma1), np.atleast_2d(sigma2)))
    w, v = torch.linalg.eigh(sigma1)
    root = (v * w.clamp(min=0).sqrt()) @ v.T
    product = root @ sigma2 @ root
    eig = torch.linalg.eigvalsh((product + product.T) / 2)
    diff = mu1 - mu2
    return float(diff @ diff + sigma1.trace() + sigma2.trace() - 2 * eig.clamp(min=0).sqrt().sum())


def feature_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between the Gaussians fitted to two feature sets ``[N, D]``."""
    return frechet_distance(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False))


def frechet_equal_size(a: np.ndarray, b: np.ndarray) -> float:
    """``feature_distance`` for two sets of the same size N: tr sqrt(S_a S_b) from the eigenvalues of the N x N Gram
    matrix ``G G^T``, ``G = A B^T`` (A, B centred), whose nonzero spectrum is that of ``S_a S_b`` times ``(N - 1)^2``.
    Equal to ``feature_distance`` (5e-6 relative at N = 3,200), faster when N < D. float64 throughout."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) != len(b):
        raise ValueError("frechet_equal_size needs two sets of the same size; use feature_distance")
    n = len(a)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ac = torch.as_tensor(a - a.mean(0), device=device)
    bc = torch.as_tensor(b - b.mean(0), device=device)
    g = ac @ bc.T
    eig = torch.linalg.eigvalsh(g @ g.T).clamp(min=0)
    # G G^T has rank <= min(N, D): the other eigenvalues are rounding noise, which the square root would amplify
    # (5e-4 relative at N = 96, D = 6 without this cut).
    rank = min(n, a.shape[1])
    eig = torch.sort(eig, descending=True).values[:rank]
    eig = torch.where(eig > 1e-12 * eig.max(), eig, torch.zeros_like(eig))
    trace_sqrt = float(eig.sqrt().sum()) / (n - 1)
    mean_term = float(((a.mean(0) - b.mean(0)) ** 2).sum())
    return mean_term + float((ac ** 2).sum() / (n - 1)) + float((bc ** 2).sum() / (n - 1)) - 2 * trace_sqrt


def kernel_distance(a: np.ndarray, b: np.ndarray) -> float:
    """KID (Binkowski et al. 2018): the unbiased MMD^2 between feature sets ``[N, D]`` under the cubic polynomial kernel
    ``(x.y / D + 1)^3``, over all pairs (no subsets). Unbiased at any sample size, unlike the Frechet distance (whose
    bias grows as the sample shrinks), so it compares sets of different sizes."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    kernel = lambda x, y: (x @ y.T / x.shape[1] + 1) ** 3  # noqa: E731
    kaa, kbb = kernel(a, a), kernel(b, b)
    m, n = len(a), len(b)
    return float((kaa.sum() - np.trace(kaa)) / (m * (m - 1)) + (kbb.sum() - np.trace(kbb)) / (n * (n - 1))
                 - 2 * kernel(a, b).mean())


def kernel_distance_blocked(a: np.ndarray, b: np.ndarray, groups_a, groups_b) -> float:
    """KID / KVD with every pair from the same group (episode) left out of all three terms. ``kernel_distance`` is
    unbiased for independent samples; frames or clips of one episode are not independent of each other, and a rollout
    is not independent of its own episode's truth. Same-episode pairs inflate the within-set terms (consecutive frames
    look alike: biased up, more so in a bin that few episodes reach) and the cross term (a rollout looks like its truth:
    biased down; a VAE round trip scored KVD -5 to -13 per bin). With the groups independent, every remaining pair is
    a pair of independent samples, so this is unbiased. ``groups_*``: the group of every row of ``a`` / ``b``."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ga, gb = np.asarray(groups_a), np.asarray(groups_b)
    kernel = lambda x, y: (x @ y.T / x.shape[1] + 1) ** 3  # noqa: E731
    off = lambda k, gx, gy: float(k[gx[:, None] != gy[None, :]].mean())  # noqa: E731 (self pairs share a group)
    return off(kernel(a, a), ga, ga) + off(kernel(b, b), gb, gb) - 2 * off(kernel(a, b), ga, gb)


# ---------------------------------------------------------------------------------------------
# Detectors: Inception (FID / KID) and I3D (FVD / KVD)
# ---------------------------------------------------------------------------------------------

def clip_starts(n_frames: int, length: int, step: int, hop: int) -> list[int]:
    """Start positions of the clips ``start + step * [0, length)`` that fit in ``n_frames`` frames."""
    span = (length - 1) * step + 1
    return list(range(0, n_frames - span + 1, hop))


def clip_frames(frames: np.ndarray, start: int, length: int, step: int) -> np.ndarray:
    return frames[start:start + (length - 1) * step + 1:step]


class Detectors:
    """The FID and FVD feature networks on one device; ``features(frames)`` gives every feature set of a video."""

    def __init__(self, device, fid: bool = True, fvd: bool = True, weights: Path = WEIGHTS,
                 frame_batch: int = 64, clip_batch: int = 8):
        self.device, self.frame_batch, self.clip_batch = device, frame_batch, clip_batch
        self.inception = self.i3d = None
        if fid:
            from pytorch_fid.inception import InceptionV3

            checked(weights, INCEPTION)
            with hub_dir(weights):  # pytorch-fid fetches its weights through the hub cache
                self.inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
        if fvd:
            self.i3d = torch.jit.load(str(checked(weights, I3D)), map_location=device).eval()

    @torch.no_grad()
    def frame_features(self, frames: np.ndarray) -> np.ndarray:
        """uint8 ``[N, H, W, 3]`` -> pool3 ``[N, 2048]`` float32."""
        out = []
        for lo in range(0, len(frames), self.frame_batch):
            x = torch.from_numpy(np.ascontiguousarray(frames[lo:lo + self.frame_batch])).to(self.device)
            x = x.permute(0, 3, 1, 2).float() / 255
            out.append(self.inception(x)[0].flatten(1).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 2048), np.float32)

    @torch.no_grad()
    def clip_features(self, frames: np.ndarray, starts: list[int], length: int, step: int) -> np.ndarray:
        """uint8 ``[N, H, W, 3]`` and clip starts -> I3D logits ``[C, 400]`` float32."""
        out = []
        for lo in range(0, len(starts), self.clip_batch):
            clips = np.stack([clip_frames(frames, s, length, step) for s in starts[lo:lo + self.clip_batch]])
            # [B, 3, T, H, W] in 0-255; contiguous: the TorchScript I3D views (b, -1, h, w) before its resize
            x = torch.from_numpy(clips).to(self.device).permute(0, 4, 1, 2, 3).float().contiguous()
            out.append(self.i3d(x, rescale=True, resize=True, return_features=True).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 400), np.float32)

    def features(self, frames: np.ndarray) -> dict:
        """Every feature set of the predicted frames ``[P, H, W, 3]`` (uint8), for ``save``."""
        out = {}
        if self.inception is not None:
            out["fid"] = self.frame_features(frames)
        if self.i3d is not None:
            for name, (length, step, hop) in CLIPS.items():
                starts = clip_starts(len(frames), length, step, hop)
                out[name] = self.clip_features(frames, starts, length, step)
                out[f"{name}_starts"] = np.asarray(starts, dtype=np.int64)
        return out


# ---------------------------------------------------------------------------------------------
# Feature files and pooling over episodes
# ---------------------------------------------------------------------------------------------

def private_tmp(path: Path, suffix: str = ".tmp") -> Path:
    """A temporary name next to ``path`` that no other process writes (jobs on other nodes writing the same file)."""
    return path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}{suffix}")


def save(path: Path, features: dict) -> None:
    """Write atomically (a shard killed mid-write leaves no partial file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = private_tmp(path, ".tmp.npz")
    np.savez(tmp, **features)
    tmp.replace(path)


def load(path: Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def truncate(features: dict, n: int) -> dict:
    """The features of the first ``n`` predicted frames (a row that covers more frames than the rollout)."""
    out = {}
    if "fid" in features:
        out["fid"] = features["fid"][:n]
    for name, (length, step, _) in CLIPS.items():
        if name in features:
            keep = features[f"{name}_starts"] + (length - 1) * step < n
            out[name], out[f"{name}_starts"] = features[name][keep], features[f"{name}_starts"][keep]
    return out


def pooled_distances(pairs: list[tuple[dict, dict]], kid: bool = False) -> dict:
    """FID / FVD of generated vs reference features pooled over episodes. ``pairs``: per episode (generated,
    reference) feature dicts; a reference covers the whole episode, so it is cut to the generated frames and clips
    (a rollout shorter than the episode). Reports the sample counts with every distance. ``kid``: also the blocked
    KID / KVD (same-episode pairs left out), as ``kid`` / ``kvd16`` / ``kvd16x4``."""
    out = {}
    if pairs and all("fid" in g and "fid" in r for g, r in pairs):
        gen = [g["fid"] for g, _ in pairs]
        ref = [r["fid"][:len(g["fid"])] for g, r in pairs]
        out["fid"] = feature_distance(np.concatenate(gen), np.concatenate(ref))
        out["fid_frames"] = int(sum(len(g) for g in gen))
        if kid and len(pairs) > 1:
            groups = np.repeat(np.arange(len(gen)), [len(g) for g in gen])
            out["kid"] = kernel_distance_blocked(np.concatenate(gen), np.concatenate(ref), groups, groups)
        for band, (first, last) in FID_BANDS.items():
            cut = lambda x: x[first - 1:last]  # noqa: E731 (frame numbers start at 1)
            a, b = np.concatenate([cut(g) for g in gen]), np.concatenate([cut(r) for r in ref])
            if len(a) > 1:
                out[f"fid_{band}"] = feature_distance(a, b)
                out[f"fid_{band}_frames"] = int(len(a))
    for name in CLIPS:
        if pairs and all(name in g and name in r for g, r in pairs):
            gen = [g[name] for g, _ in pairs]
            ref = [r[name][:len(g[name])] for g, r in pairs]
            if not all(np.array_equal(g[f"{name}_starts"], r[f"{name}_starts"][:len(g[name])]) for g, r in pairs):
                raise ValueError(f"{name}: generated and reference clips start at different frames")
            n = int(sum(len(g) for g in gen))
            if n > 1:
                out[name] = feature_distance(np.concatenate(gen), np.concatenate(ref))
                out[f"{name}_clips"] = n
                if kid and len(pairs) > 1:
                    groups = np.repeat(np.arange(len(gen)), [len(g) for g in gen])
                    out[name.replace("fvd", "kvd")] = kernel_distance_blocked(np.concatenate(gen), np.concatenate(ref), groups, groups)
    return out


def horizon_bins(gen: dict, ref: dict, bin_size: int = 32, min_episodes: int = 2, clip_set: str = "fvd16") -> list[dict]:
    """Per bin of ``bin_size`` predicted frames, over the episodes that reach the bin's last frame: blocked KID
    (x1000) and FID of the frames, blocked KVD of the ``clip_set`` clips starting in the bin, with the counts.
    ``gen`` / ``ref``: episode key -> feature dict (``truncate``d to the rollout). The horizon curve of the WM evals."""
    bins, lo = [], 0
    while True:
        keys = sorted(k for k in gen if len(gen[k]["fid"]) >= lo + bin_size)
        if len(keys) < min_episodes:
            break
        frames = lambda d: np.concatenate([d[k]["fid"][lo:lo + bin_size] for k in keys])  # noqa: E731
        frame_groups = np.repeat(np.arange(len(keys)), bin_size)
        row = {"first": lo + 1, "last": lo + bin_size, "episodes": len(keys),
               "episode_set": hashlib.sha256(" ".join(map(str, keys)).encode()).hexdigest()[:12],
               "kid_x1000": 1000 * kernel_distance_blocked(frames(gen), frames(ref), frame_groups, frame_groups),
               "fid": frechet_equal_size(frames(gen), frames(ref))}
        if clip_set and all(clip_set in gen[k] and clip_set in ref[k] for k in keys):
            in_bin = lambda d, k: (d[k][f"{clip_set}_starts"] >= lo) & (d[k][f"{clip_set}_starts"] < lo + bin_size)  # noqa: E731
            clips = lambda d: np.concatenate([d[k][clip_set][in_bin(d, k)] for k in keys])  # noqa: E731
            clip_groups = lambda d: np.repeat(np.arange(len(keys)), [int(in_bin(d, k).sum()) for k in keys])  # noqa: E731
            row["clips"] = int(len(clips(gen)))
            if row["clips"] > 1 and len(set(clip_groups(gen))) > 1:
                row["kvd"] = kernel_distance_blocked(clips(gen), clips(ref), clip_groups(gen), clip_groups(ref))
        bins.append(row)
        lo += bin_size
    return bins


def pixel_bins(scores: dict, bins: list[dict], keys=PIXEL_KEYS) -> None:
    """Fill each bin's mean PSNR / SSIM / LPIPS over the episodes that reach it. ``scores``: episode key ->
    per-predicted-frame lists (frame 1 first)."""
    for b in bins:
        reach = sorted(k for k in scores if len(scores[k][keys[0]]) >= b["last"])
        for metric in keys:
            if all(metric in scores[k] for k in reach):
                b[metric] = float(np.mean([v for k in reach for v in scores[k][metric][b["first"] - 1:b["last"]]]))
