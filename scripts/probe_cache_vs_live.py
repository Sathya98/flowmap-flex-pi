#!/usr/bin/env python
"""Why do offline (cached-clip) samples sit far from the cached target while the deployed policy's first action
tracks the joint state? Three ways to run the same clip through the same checkpoint:

  A  cache path   : CachedLatentDataset sample -> model.build_inputs -> flowmap_sample_spread.sample_paths
  C  live path    : raw RobotVideoDataset sample (frozen encoders run here) -> build_inputs -> sample_paths
  D  deploy path  : model.infer_action(...) with the raw sample's first frame, depth, proprio and text context,
                    as experiments/robotwin/flexpi_policy/deploy_policy.py calls it (full joint, K steps)

For each: the per-key relative error between A's and C's inputs, the chunk's rmse against the cached target and
|a_0 - proprio_0| in z-scored units (the deployed policy logs ~0.01; the smoke bank showed up to 3.5).

    python scripts/probe_cache_vs_live.py --bank BANK --clip-ids 1,3,4,5 --spec lmd=CKPT [--spec fm=CKPT] --out DIR
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import default_collate

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import flowmap_sample_spread as fss  # noqa: E402
from flexpi.datasets.latent_cache import CachedLatentDataset  # noqa: E402
from flexpi.utils import misc  # noqa: E402
from flexpi.utils.config_resolvers import register_default_resolvers  # noqa: E402

register_default_resolvers()
log = fss.log


def rel_err(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def summarize(chunk, gt, proprio0):
    chunk = np.asarray(chunk, np.float64)
    return dict(rmse=float(np.sqrt(np.mean((chunk - gt) ** 2))),
                a0_minus_proprio=float(np.sqrt(np.mean((chunk[0] - proprio0) ** 2))),
                a0_minus_gt0=float(np.sqrt(np.mean((chunk[0] - gt[0]) ** 2))))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bank", required=True)
    p.add_argument("--clip-ids", default="1,3,4,5")
    p.add_argument("--spec", action="append", required=True)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(a.bank) / "clips.json").read_text())
    clips = {c["clip_id"]: c for c in manifest["clips"]}
    ids = [int(x) for x in a.clip_ids.split(",")]
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
        cfg = compose(config_name=manifest["config"])
    misc.register_work_dir(out)
    torch.manual_seed(0)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda",
                        skip_dit_load_from_pretrain=True, load_text_encoder=False)
    model.eval().requires_grad_(False)
    raw = instantiate(cfg.data.train)
    cached = CachedLatentDataset(manifest["cache"], raw, require_complete=False)
    active = tuple(n for n in fss.STREAMS if n in model.flow_map.streams)
    windows = np.asarray(cached.cache.array("windows"))
    log(f"model + data ready; active {active}; clips {ids}")

    # Inputs for every clip, both paths (built once; checkpoints are swapped below).
    per_clip = {}
    for cid in ids:
        c = clips[cid]
        w = c["window"]
        raw_idx = int(windows[w])
        assert raw_idx == c["raw_index"], (raw_idx, c)
        cache_sample = cached[w]
        raw_sample = raw._get(raw_idx)            # _get: no random fallback on exceptions
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inputs_a = model.build_inputs(default_collate([cache_sample]))
            inputs_c = model.build_inputs(default_collate([raw_sample]))
        errs = {}
        for key in sorted(set(inputs_a) & set(inputs_c)):
            va, vc = inputs_a[key], inputs_c[key]
            if torch.is_tensor(va) and torch.is_tensor(vc):
                errs[key] = rel_err(va, vc) if va.shape == vc.shape else f"shape {tuple(va.shape)} vs {tuple(vc.shape)}"
            elif va != vc:
                errs[key] = f"{va!r} vs {vc!r}"
        errs["proprio[0] cache vs raw"] = rel_err(cache_sample["proprio"][0], raw_sample["proprio"][0])
        errs["prompt equal"] = cache_sample["prompt"] == raw_sample.get("prompt", raw_sample.get("instruction", ""))
        errs["context_mask all ones (cache, raw)"] = (bool(cache_sample["context_mask"].all()), bool(raw_sample["context_mask"].all()))
        log(f"clip {cid} ({c['task']} ep {c['episode']} f {c['frame']}): input rel errs A vs C: "
            + ", ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in errs.items()))
        per_clip[cid] = dict(clip=c, cache_sample=cache_sample, raw_sample=raw_sample, errs=errs,
                             gt=inputs_a["action"][0].float().cpu().numpy(),
                             proprio0=np.asarray(cache_sample["proprio"][0], np.float64))

    results = {"clips": {cid: dict(clip=d["clip"], input_errs=d["errs"]) for cid, d in per_clip.items()}, "runs": {}}
    for spec in a.spec:
        name, ckpt = spec.split("=", 1)
        fss.zero_jump_input(model)
        model.load_checkpoint(ckpt, optimizer=None, strict_shape=True)
        model.eval().requires_grad_(False)
        log(f"{name}: loaded {ckpt} (jump input zero: {fss.jump_input_is_zero(model)})")
        res = {}
        for cid, d in per_clip.items():
            r = {}
            # Rebuilt after the load: the context's proprio token comes from this checkpoint's proprio_encoder.
            # (Job 28805308 reused the pre-load build here, which is how the bug showed up.)
            built = (("A_cache", fss.build_inputs(model, default_collate([d["cache_sample"]]))),
                     ("C_live", fss.build_inputs(model, default_collate([d["raw_sample"]]))))
            for tag, inputs in built:
                clean = fss.clean_state(inputs)
                noise = fss.make_noise(clean, active, [1000 + cid], model.device)
                x = fss.sample_paths(model, inputs, noise, a.steps, diagonal=False, active=active)
                r[tag] = summarize(x["action"][0].float().cpu().numpy(), d["gt"], d["proprio0"])
            # D: the deploy call. First frame of every camera, the raw depth and intrinsics, proprio[0], the text.
            try:
                from flexpi.per_cam_compose import compose_from_per_cam
                s = d["raw_sample"]
                per_cam = {k: v[None, :, 0].to(device=model.device, dtype=model.torch_dtype) for k, v in s["per_cam"].items()}
                per_cam_5d = {k: v.unsqueeze(2) for k, v in per_cam.items()}
                composite = compose_from_per_cam(per_cam_5d, model._layout, model._slot_key_map)[:, :, 0]
                per_cam_depth = {k: v[None, None, 0].contiguous() for k, v in s["per_cam_depth"].items()} if "per_cam_depth" in s else None
                K = s.get("camera_intrinsics")
                out_d = model.infer_action(
                    context=s["context"][None], context_mask=s["context_mask"][None], input_image=composite,
                    action_horizon=int(d["gt"].shape[0]), num_video_frames=int(cfg.data.train.num_frames),
                    proprio=s["proprio"][0][None], num_inference_steps=a.steps, seed=1000 + cid, rand_device="cpu",
                    per_cam=per_cam, per_cam_depth=per_cam_depth,
                    camera_intrinsics=None if K is None else torch.as_tensor(K),
                    joint_video=True, joint_dino=True, joint_pointmap=True,
                    present_video=True, present_dino=True, present_pointmap=True)
                r["D_deploy"] = summarize(out_d["action"].float().cpu().numpy(), d["gt"], d["proprio0"])
            except Exception:
                r["D_deploy"] = {"error": traceback.format_exc()}
                log("deploy path failed:\n" + r["D_deploy"]["error"])
            log(f"  clip {cid}: " + "  ".join(
                f"{tag}: rmse {v['rmse']:.3f} |a0-p0| {v['a0_minus_proprio']:.3f}" if "rmse" in v else f"{tag}: error"
                for tag, v in r.items()))
            res[cid] = r
        results["runs"][name] = res
        (out / "probe.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
    log(f"wrote {out / 'probe.json'}")


if __name__ == "__main__":
    main()
