#!/usr/bin/env python
"""GPU gate for flowmap_core.video_metrics with the real networks (weights in tools/metric_weights), no model needed.

Frames: ``--video`` (an mp4, read with OpenCV; e.g. a RoboTwin eval video or a LeRobot camera file) or, without one,
a smooth synthetic scene (moving coloured squares) so the check runs anywhere. Checks:

1. FrameMetrics: PSNR / SSIM / LPIPS of a video against itself are 100 / 1 / 0; a blurred copy scores worse than
   the original on every metric and better than a static copy (frame 0 held).
2. Detectors: FID and blocked KID of the truth against itself are ~0; blur < static; FVD16 / FVD16x4 when the video
   has >= 16 (61) frames, same ordering.
3. FID against an independent implementation: the frames of the truth and the blurred copy are written as PNGs and
   scored by ``python -m pytorch_fid``; our FID on the same frames must agree to ``--tolerance`` (relative).

    python scripts/check_video_metrics.py --out SCRATCH_DIR [--video rollout.mp4] [--frames 96]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from flowmap_core import video_metrics as vm


def synthetic(n, h=256, w=320, seed=0):
    rng = np.random.default_rng(seed)
    frames = np.zeros((n, h, w, 3), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx / w * 255), (yy / h * 255), np.full((h, w), 80)], -1)
    colours = rng.integers(0, 256, (4, 3))
    for t in range(n):
        f = base.copy()
        for k in range(4):
            cx = int((0.2 + 0.15 * k) * w + 40 * np.sin(0.1 * t + k))
            cy = int((0.3 + 0.1 * k) * h + 30 * np.cos(0.13 * t + k))
            f[max(cy - 20, 0):cy + 20, max(cx - 20, 0):cx + 20] = colours[k]
        frames[t] = np.clip(f, 0, 255)
    return frames


def read_video(path, n):
    import cv2
    cap = cv2.VideoCapture(str(path))
    out = []
    while len(out) < n:
        ok, bgr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(out) < 4:
        raise RuntimeError(f"{path}: {len(out)} frames read")
    return np.stack(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--video", default=None)
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--tolerance", type=float, default=1e-3)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = read_video(a.video, a.frames) if a.video else synthetic(a.frames)
    blur = np.stack([np.asarray(Image.fromarray(f).filter(ImageFilter.GaussianBlur(1.5))) for f in real])
    static = np.repeat(real[:1], len(real), axis=0)
    report = {"frames": int(len(real)), "shape": list(real.shape[1:]), "device": str(device), "video": a.video}

    fm = vm.FrameMetrics(device)
    same = fm.means(real, real)
    r_blur, r_static = fm.means(blur, real), fm.means(static, real)
    report["frame_metrics"] = {"self": same, "blur": r_blur, "static": r_static}
    assert same["psnr"] == 100.0 and abs(same["ssim"] - 1) < 1e-6 and same["lpips"] < 1e-5, same
    assert r_blur["psnr"] > r_static["psnr"] and r_blur["ssim"] > r_static["ssim"] and r_blur["lpips"] < r_static["lpips"], (r_blur, r_static)

    det = vm.Detectors(device, fid=True, fvd=len(real) >= 16)
    feats = {k: det.features(v) for k, v in (("real", real), ("blur", blur), ("static", static))}
    groups = np.arange(len(real))
    dist = {}
    for k in feats:
        d = {"fid": vm.feature_distance(feats[k]["fid"], feats["real"]["fid"]),
             "kid_x1000": 1000 * vm.kernel_distance_blocked(feats[k]["fid"], feats["real"]["fid"], groups, groups)}
        for name in vm.CLIPS:
            if name in feats[k] and len(feats[k][name]) > 1:
                d[name] = vm.feature_distance(feats[k][name], feats["real"][name])
                d[f"{name}_clips"] = int(len(feats[k][name]))
        dist[k] = d
    report["distances"] = dist
    assert dist["real"]["fid"] < 0.5 and abs(dist["real"]["kid_x1000"]) < 1e-6, dist["real"]
    # Frame-level FID / KID see a static copy as sharp, valid frames (on a scene with little motion it can score
    # closer to the truth than a blur), so only "far from zero" is required of them; the clip-level FVD sees the
    # missing motion, so there blur < static must hold (job 28803418: static FVD16 174 vs blur 48, FID 30 vs 60).
    assert dist["blur"]["fid"] > 1 and dist["static"]["fid"] > 1, dist
    assert dist["blur"]["kid_x1000"] > 0.1 and dist["static"]["kid_x1000"] > 0.1, dist
    for name in vm.CLIPS:
        if name in dist["real"]:
            assert dist["real"][name] < 0.5 and dist["blur"][name] < dist["static"][name], (name, dist)

    # Independent FID: pytorch-fid's own loader on PNGs of the same frames (hub pointed at the shared weights).
    for kind, frames in (("real", real), ("blur", blur)):
        d = out / "png" / kind
        d.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames):
            Image.fromarray(f).save(d / f"{i:04d}.png")
    env = dict(**__import__("os").environ, TORCH_HOME=str(vm.WEIGHTS))
    cli = subprocess.run([sys.executable, "-m", "pytorch_fid", str(out / "png" / "real"), str(out / "png" / "blur"),
                          "--device", str(device), "--dims", "2048", "--num-workers", "2"],
                         capture_output=True, text=True, env=env)
    ref = float(cli.stdout.strip().split()[-1])
    ours = vm.feature_distance(feats["blur"]["fid"], feats["real"]["fid"])
    report["pytorch_fid"] = {"cli": ref, "ours": ours, "rel": abs(ours - ref) / max(ref, 1e-9)}
    assert report["pytorch_fid"]["rel"] < a.tolerance, report["pytorch_fid"]
    (out / "check_video_metrics.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    print("check_video_metrics: OK")


if __name__ == "__main__":
    main()
