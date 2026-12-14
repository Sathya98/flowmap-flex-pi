#!/usr/bin/env python
"""Open-loop evaluation of FlexPi checkpoints on recorded, held-out expert episodes: predicted video quality,
action error against the expert, and how much the outputs move with the noise seed.

Every input goes through the same policy class the RoboTwin sim eval uses
(``experiments/robotwin/flexpi_policy/deploy_policy.py:get_model``, the settings of
``scripts/slurm/flowmap_robotwin_eval.sbatch``: unseen instructions, full joint generation, eager BF16, seed 42), on
observations read from collection HDF5 files (``script/collect_data_bimodal.py`` output: 3 cameras RGB-D +
intrinsics, joint state, 50 Hz) instead of a live simulator. At every anchor step k (0, 32, 64, ... while k + 32 is
in the episode) the model predicts from the observation at k; its 9 video frames show steps k + 4j (j = 0..8,
frame 0 = the VAE round trip of the observation), which are compared with the recorded frames at k + 4j, composed
into the model's 384x320 layout by the policy's own image path. The video prediction does not read the action
tokens (one-way attention), so it is a forecast of the expert's future, scored against what the expert did.

Per (checkpoint, NFE), on the head-camera slot and on the full composite:
  psnr / ssim / lpips per horizon j        paired with the recorded frame (PSNR rewards blur: a mean wins it)
  sharpness ratio                          variance of the Laplacian, predicted / recorded (< 1 = blurrier)
  FID / KID features                       Inception pool3 of predicted and recorded head frames (report pools them)
  action rmse                              predicted 32-step chunk vs the recorded joints at k+1..k+32 (rad)
Seed tests (no decoding):
  spread    at the first SPREAD_ANCHORS anchors of every episode, SPREAD_SEEDS seeds: the RMS deviation of the
            action chunk (rad) and of the future video latents across seeds, and each arm's displacement per seed
  choice    on CHOICE_TASK (click_bell_either: a flat 50/50 arm coin), anchor 0, CHOICE_SEEDS seeds: which arm
            moves and how much the other one does (blend = min/max of the two arms' displacement)

    # one GPU per (checkpoint, shard); each process loads one checkpoint
    python scripts/heldout_video_eval.py run --name end --ckpt CKPT --stats STATS --raw RAW_ROOT \\
        --tasks click_bell_either,... --configs bimodal_heldout_clean,bimodal_heldout_randomized --shard 0/2 --out OUT
    python scripts/heldout_video_eval.py report --out OUT        # CPU: tables in OUT/report.md, OUT/report.json
"""
import argparse
import datetime
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CAMS = ("head_camera", "left_camera", "right_camera")
STRIDE, HORIZON = 4, 32          # video frame j shows step k + 4j; 32-step action chunk
LEFT, RIGHT, GRIPPERS = slice(0, 6), slice(7, 13), (6, 13)   # RoboTwin 14-D joint vector


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Episodes (CPU)
# ---------------------------------------------------------------------------------------------

def list_episodes(raw, tasks, configs):
    """[(task, config, episode index, hdf5 path)] of every recorded episode, sorted."""
    out = []
    for t in tasks:
        for c in configs:
            d = Path(raw) / t / c / "data"
            for p in sorted(d.glob("episode*.hdf5"), key=lambda p: int(p.stem[len("episode"):])):
                out.append((t, c, int(p.stem[len("episode"):]), p))
    return out


def episode_meta(h5_path, index):
    """Scene seed, the expert's branch and the eval-style unseen instruction of one recorded episode."""
    unit = Path(h5_path).parent.parent
    seeds = (unit / "seed.txt").read_text().split()
    seed = int(seeds[index]) if index < len(seeds) else None
    info = json.loads((unit / "scene_info.json").read_text()).get(f"episode_{index}", {})
    branch = (info.get("bimodal") or {}).get("branch")
    instr = json.loads((unit / "instructions" / f"episode{index}.json").read_text())
    pool = instr.get("unseen") or instr.get("seen")
    # script/eval_policy.py draws the unseen instruction with RandomState(scene seed); same rule on the recorded list
    instruction = str(np.random.RandomState(seed if seed is not None else index).choice(pool))
    return {"seed": seed, "branch": branch, "instruction": instruction}


class Episode:
    """Lazy reader of one collection HDF5: ``obs(t)`` is a RoboTwin observation as get_obs() returns it (the fields
    the policy reads), ``state`` the joint vector per frame."""

    def __init__(self, path):
        import h5py

        self.f = h5py.File(path, "r")
        self.state = np.asarray(self.f["joint_action/vector"], dtype=np.float64)
        self.length = len(self.state)

    def obs(self, t):
        import cv2

        o = {}
        for cam in CAMS:
            g = self.f[f"observation/{cam}"]
            # collection stores cv2.imencode bytes of the simulator's RGB array; imdecode gives it back as is
            # (script/convert_robotwin_to_lerobot.py treats it the same way)
            rgb = cv2.imdecode(np.frombuffer(g["rgb"][t], np.uint8), cv2.IMREAD_COLOR)
            o[cam] = {"rgb": rgb, "depth": np.asarray(g["depth"][t]), "intrinsic_cv": np.asarray(g["intrinsic_cv"][t])}
        return {"observation": o, "joint_action": {"vector": self.state[t].copy()}}

    def anchors(self):
        return list(range(0, self.length - HORIZON, HORIZON))   # k + 32 <= length - 1

    def close(self):
        self.f.close()


def arm_displacement(chunk, state):
    """Max over the chunk of each arm's joint-space distance from the current state (rad)."""
    chunk, state = np.asarray(chunk, np.float64), np.asarray(state, np.float64)
    dl = float(np.linalg.norm(chunk[:, LEFT] - state[LEFT], axis=1).max())
    dr = float(np.linalg.norm(chunk[:, RIGHT] - state[RIGHT], axis=1).max())
    return dl, dr


ARMS = list(range(0, 6)) + list(range(7, 13))


def jerk(chunk):
    """RMS second difference of the arm joints along the chunk (rad per step^2)."""
    c = np.asarray(chunk, np.float64)[:, ARMS]
    return float(np.sqrt(np.mean(np.diff(c, 2, axis=0) ** 2))) if len(c) > 2 else float("nan")


def first_pc_share(chunks):
    """Share of the between-seed variance of the arm chunks in its first principal component: near 1 = the seeds
    differ along one coherent direction (alternatives), low = independent jitter per step and joint."""
    d = np.asarray(chunks, np.float64)[:, :, ARMS]
    d = (d - d.mean(0)).reshape(len(d), -1)
    sv = np.linalg.svd(d, compute_uv=False) ** 2
    return float(sv[0] / sv.sum()) if sv.sum() > 0 else float("nan")


def laplacian_var(frame):
    import cv2

    return float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


# ---------------------------------------------------------------------------------------------
# Model side (GPU)
# ---------------------------------------------------------------------------------------------

def build_policy(ckpt, stats, prompt_cache):
    """The sim eval's policy: the same usr_args scripts/slurm/flowmap_robotwin_eval.sbatch gives
    eval_robotwin_single.py, which forwards them to get_model (experiments/robotwin/eval_robotwin_single.py)."""
    sys.path.insert(0, str(REPO / "experiments" / "robotwin"))
    from flexpi_policy.deploy_policy import get_model

    usr_args = {
        "policy_name": "flexpi_policy", "ckpt_setting": str(ckpt), "seed": 42, "instruction_type": "unseen",
        "sim_cfg_path": str(REPO / "configs" / "sim_robotwin.yaml"), "sim_cfg_name": "sim_robotwin.yaml",
        "sim_task": "robotwin_unified_flex_3cam_384_1e-4", "mixed_precision": "bf16", "device": "cuda",
        "dataset_stats_path": str(stats), "action_horizon": None, "replan_steps": 32, "num_inference_steps": 4,
        "sigma_shift": None, "text_cfg_scale": 1.0, "negative_prompt": "", "rand_device": "cpu", "tiled": False,
        "timing_enabled": False, "offload_text_encoder": True, "torch_compile": False, "attn_backend": "sdpa",
        "compile_encoders": False, "use_per_cam": True, "dynamic_step_skip": False,
        **{f"infer_{m}_{s}": True for m in ("joint", "present") for s in ("video", "dino", "pointmap")},
        "prompt_cache_dir": str(prompt_cache),
    }
    return get_model(usr_args), usr_args


class Runner:
    def __init__(self, policy):
        import torch

        self.torch, self.policy, self.model = torch, policy, policy.model
        layout, keys = getattr(self.model, "_layout", None), getattr(self.model, "_slot_key_map", {}) or {}
        self.slots = {}
        if layout is not None:
            for sl in layout.slots:
                self.slots[keys.get(sl.key, sl.key)] = (sl.top, sl.left, sl.h, sl.w)
        if "cam_high" not in self.slots:
            raise RuntimeError(f"no cam_high slot in the model's layout: {self.slots}")

    def crop(self, frames, cam="cam_high"):
        top, left, h, w = self.slots[cam]
        return frames[..., top:top + h, left:left + w, :]

    def composite(self, obs):
        """The recorded frame in the model's pixel space: the policy's per-cam resize + compose, uint8 [384, 320, 3]
        (the same float -> uint8 conversion as the model's latent decoder)."""
        p = self.policy
        t = p._build_robotwin_image_tensor(obs, per_cam=p._build_robotwin_per_cam_tensors(obs))[0]
        return ((t.float().clamp(-1, 1) + 1.0) * 127.5).to(self.torch.uint8).permute(1, 2, 0).cpu().numpy()

    def predict(self, obs, instruction, nfe, seed, decode):
        """(chunk [32, 14] rad, normalized action [32, D], future video latents, decoded frames [9, H, W, 3] or None)."""
        self.policy.num_inference_steps = int(nfe)
        chunk, pred = self.policy._infer_action_chunk(obs, instruction, seed=int(seed), probe=True)
        lat = pred.get("video_latents")
        frames = None
        if decode and lat is not None:
            frames = np.stack([np.asarray(f) for f in self.model._decode_latents(
                lat.to(device=self.model.device, dtype=self.model.torch_dtype))])
        act = pred["action"].float().reshape(-1, pred["action"].shape[-1]).cpu().numpy()
        return np.asarray(chunk, np.float64), act, (None if lat is None else lat.float()), frames


def run(args):
    import torch

    from flowmap_core.video_metrics import Detectors, FrameMetrics

    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    eps = list_episodes(args.raw, args.tasks.split(","), args.configs.split(","))
    eps = [e for n, e in enumerate(eps) if n % shard_n == shard_i]
    out = Path(args.out) / args.name / f"shard{shard_i}of{shard_n}"
    (out / "done").mkdir(parents=True, exist_ok=True)
    (out / "strips").mkdir(exist_ok=True)
    nfes = [int(x) for x in args.nfes.split(",")]
    log(f"{args.name}: {len(eps)} episodes in shard {args.shard}, nfes {nfes}, ckpt {args.ckpt}")
    policy, usr_args = build_policy(args.ckpt, args.stats, Path(args.out) / "prompt_cache")
    runner = Runner(policy)
    (out / "usr_args.json").write_text(json.dumps({**usr_args, "slots": runner.slots}, indent=1, default=str))
    dev = torch.device("cuda")
    fm = FrameMetrics(dev, ssim=True, lpips=True)
    det = Detectors(dev, fid=True, fvd=False)
    strips_done = {json.loads(l)["task"] for l in open(out / "strips.jsonl")} if (out / "strips.jsonl").exists() else set()
    for n_ep, (task, config, index, path) in enumerate(eps):
        tag = f"{task}__{config}__ep{index:03d}"
        if (out / "done" / tag).exists():
            continue
        # the collector writes instructions/ only once a unit is complete: an episode of an unfinished unit has its
        # hdf5 but no instruction to prompt with, so it is skipped (filtered here, after the shard split, so the
        # shard assignment of every other episode is unchanged)
        if not (Path(path).parent.parent / "instructions" / f"episode{index}.json").exists():
            log(f"{args.name}: skip {tag}: no instruction file (collection unit incomplete)")
            continue
        t0 = time.time()
        meta = episode_meta(path, index)
        ep = Episode(path)
        rec_base = {"task": task, "config": config, "episode": index, "scene_seed": meta["seed"],
                    "branch": meta["branch"], "instruction": meta["instruction"], "length": ep.length,
                    "group": zlib.crc32(tag.encode()) & 0x7FFFFFFF}
        records, spreads, choices, feats = [], [], [], {"gt": [], **{f"nfe{k}": [] for k in nfes}}
        for a_idx, k in enumerate(ep.anchors()):
            obs = ep.obs(k)
            gt = np.stack([runner.composite(ep.obs(k + STRIDE * j)) for j in range(HORIZON // STRIDE + 1)])
            gt_head = runner.crop(gt)
            feats["gt"].append(det.frame_features(np.ascontiguousarray(gt_head[1:])).astype(np.float16))
            truth = ep.state[k + 1:k + 1 + HORIZON]
            truth0 = ep.state[k:k + HORIZON]
            strip = [gt_head]
            for nfe in nfes:
                chunk, _, _, frames = runner.predict(obs, meta["instruction"], nfe, args.seed, decode=True)
                if frames is None or len(frames) != len(gt) or chunk.shape[1] != 14:
                    raise RuntimeError(f"unexpected prediction: frames {None if frames is None else frames.shape}, "
                                       f"recorded {gt.shape}, chunk {chunk.shape}")
                head = runner.crop(frames)
                mh, mf = fm(head, gt_head), fm(frames, gt)
                feats[f"nfe{nfe}"].append(det.frame_features(np.ascontiguousarray(head[1:])).astype(np.float16))
                err = chunk[:len(truth)] - truth
                dl, dr = arm_displacement(chunk, ep.state[k])
                records.append({**rec_base, "anchor": k, "anchor_index": a_idx, "nfe": nfe,
                                **{f"head_{m}": v for m, v in mh.items()}, **{f"full_{m}": v for m, v in mf.items()},
                                "sharp_ratio": [laplacian_var(p) / max(laplacian_var(g), 1e-6)
                                                for p, g in zip(head, gt_head)],
                                "act_rmse_arms": float(np.sqrt(np.mean(err[:, list(range(0, 6)) + list(range(7, 13))] ** 2))),
                                "act_rmse_arms_offset0": float(np.sqrt(np.mean(
                                    (chunk[:len(truth0)] - truth0)[:, list(range(0, 6)) + list(range(7, 13))] ** 2))),
                                "act_mae_grippers": float(np.mean(np.abs(err[:, list(GRIPPERS)]))),
                                "disp_left": dl, "disp_right": dr,
                                "jerk": jerk(chunk), "jerk_truth": jerk(np.concatenate([ep.state[k:k + 1], truth])),
                                "truth_disp": arm_displacement(truth, ep.state[k])})
                strip.append(head)
            if task not in strips_done and a_idx == 0:
                import cv2

                rows = [cv2.resize(np.concatenate(list(s), axis=1), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                        for s in strip]   # GT, then one row per NFE; half size
                cv2.imwrite(str(out / "strips" / f"{tag}_k{k}.png"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
                with open(out / "strips.jsonl", "a") as f:
                    f.write(json.dumps({"task": task, "file": f"{tag}_k{k}.png", "rows": ["gt"] + [f"nfe{n}" for n in nfes]}) + "\n")
                strips_done.add(task)
            if a_idx < args.spread_anchors:
                for nfe in nfes:
                    chunks, lats, disp = [], [], []
                    for s in range(args.spread_seeds):
                        chunk, _, lat, _ = runner.predict(obs, meta["instruction"], nfe, 1000 + s, decode=False)
                        chunks.append(chunk)
                        if lat is not None:   # [1, C, T, H, W] or [C, T, H, W]: keep the future latent frames
                            lat = lat[0] if lat.dim() == 5 else lat
                            lat = lat[:, 1:]
                        lats.append(lat)
                        disp.append(arm_displacement(chunk, ep.state[k]))
                    c = np.stack(chunks)
                    arms = list(range(0, 6)) + list(range(7, 13))
                    rec = {**rec_base, "anchor": k, "anchor_index": a_idx, "nfe": nfe, "seeds": args.spread_seeds,
                           "act_spread_arms": float(np.sqrt(c[:, :, arms].var(0).mean())),
                           "act_spread_grippers": float(np.sqrt(c[:, :, list(GRIPPERS)].var(0).mean())),
                           "act_rmse_to_truth_mean_of_seeds": float(np.sqrt(np.mean(
                               (c.mean(0)[:len(truth)] - truth)[:, arms] ** 2))),
                           "act_rmse_to_truth_per_seed": float(np.sqrt(np.mean(
                               (c[:, :len(truth)] - truth[None])[:, :, arms] ** 2))),
                           "disp": disp, "jerk_mean": float(np.mean([jerk(x) for x in c])),
                           "jerk_truth": jerk(np.concatenate([ep.state[k:k + 1], truth])),
                           "first_pc_share": first_pc_share(c)}
                    if lats[0] is not None:
                        L = torch.stack(lats)        # [S, C, T, H, W]
                        rec["video_lat_spread_rel"] = float(L.var(0, unbiased=False).mean().sqrt() / L.pow(2).mean().sqrt())
                    spreads.append(rec)
            if task == args.choice_task and a_idx == 0:
                for nfe in nfes:
                    disp = [arm_displacement(runner.predict(obs, meta["instruction"], nfe, 2000 + s, decode=False)[0],
                                             ep.state[k]) for s in range(args.choice_seeds)]
                    choices.append({**rec_base, "nfe": nfe, "seeds": args.choice_seeds, "disp": disp,
                                    "truth_disp": arm_displacement(truth, ep.state[k])})
        ep.close()
        for name, rows in (("records", records), ("spread", spreads), ("choice", choices)):
            if rows:
                with open(out / f"{name}.jsonl", "a") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
        np.savez(out / "done" / f"{tag}.npz", **{k: np.concatenate(v) if v else np.zeros((0, 2048), np.float16)
                                                 for k, v in feats.items()})
        (out / "done" / tag).write_text(json.dumps({"time_s": round(time.time() - t0, 1), "anchors": len(ep.anchors())}))
        log(f"{args.name} [{n_ep + 1}/{len(eps)}] {tag}: {len(ep.anchors())} anchors, {time.time() - t0:.0f} s")
    (out / "finished").write_text(datetime.datetime.now().isoformat())
    log(f"{args.name} shard {args.shard} finished")


# ---------------------------------------------------------------------------------------------
# Report (CPU)
# ---------------------------------------------------------------------------------------------

def _read(out, name):
    rows = []
    for p in sorted(Path(out).glob(f"*/shard*/{name}.jsonl")):
        ckpt = p.parent.parent.name
        rows += [{**json.loads(l), "ckpt": ckpt} for l in open(p)]
    return rows


def _mean(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(x)) if x else float("nan")


def report(args):
    from flowmap_core.video_metrics import frechet_distance, kernel_distance_blocked

    out = Path(args.out)
    recs, spreads, choices = _read(out, "records"), _read(out, "spread"), _read(out, "choice")
    ckpts = sorted({r["ckpt"] for r in recs})
    nfes = sorted({r["nfe"] for r in recs})
    res = {"video": {}, "fid": {}, "spread": {}, "choice": {}, "per_task": {}}
    lines = [f"# Held-out open-loop eval ({datetime.datetime.now():%Y-%m-%d %H:%M})", "",
             f"{len({(r['task'], r['config'], r['episode']) for r in recs if r['ckpt'] == ckpts[0]})} episodes, "
             f"{len({(r['task'], r['config'], r['episode'], r['anchor']) for r in recs if r['ckpt'] == ckpts[0]})} anchors per checkpoint", ""]
    # paired frame metrics, head slot, by horizon (j = 0 is the VAE round trip of the observation)
    lines += ["## Predicted video vs the recorded future (head camera slot)", "",
              "| ckpt | NFE | PSNR j=1..8 | SSIM | LPIPS | sharpness pred/GT | PSNR j=0 (VAE) | full-composite LPIPS | action rmse (rad, arms) | jerk / expert |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in ckpts:
        for n in nfes:
            rs = [r for r in recs if r["ckpt"] == c and r["nfe"] == n]
            v = {m: _mean([x for r in rs for x in r[f"head_{m}"][1:]]) for m in ("psnr", "ssim", "lpips")}
            v.update(sharp=_mean([x for r in rs for x in r["sharp_ratio"][1:]]), psnr0=_mean([r["head_psnr"][0] for r in rs]),
                     full_lpips=_mean([x for r in rs for x in r["full_lpips"][1:]]), act=_mean([r["act_rmse_arms"] for r in rs]),
                     jerk_ratio=_mean([r["jerk"] / r["jerk_truth"] for r in rs if r.get("jerk_truth")]),
                     by_h={m: [_mean([r[f"head_{m}"][j] for r in rs]) for j in range(9)] for m in ("psnr", "ssim", "lpips")})
            res["video"][f"{c}/nfe{n}"] = v
            lines.append(f"| {c} | {n} | {v['psnr']:.2f} | {v['ssim']:.3f} | {v['lpips']:.3f} | {v['sharp']:.2f} | "
                         f"{v['psnr0']:.2f} | {v['full_lpips']:.3f} | {v['act']:.4f} | {v['jerk_ratio']:.2f} |")
    lines += ["", "LPIPS by horizon j = 1..8:", ""]
    for key, v in res["video"].items():
        lines.append(f"- {key}: " + " ".join(f"{x:.3f}" for x in v["by_h"]["lpips"][1:]))
    # distribution metrics on head frames
    lines += ["", "## FID / KID, predicted vs recorded head frames (all horizons pooled; KID x1e3, episode-blocked)", "",
              "| ckpt | NFE | frames | FID | KID |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for c in ckpts:
        files = sorted(out.glob(f"{c}/shard*/done/*.npz"))
        groups = {}
        data = {}
        for i, p in enumerate(files):
            with np.load(p) as f:
                for k in f.files:
                    data.setdefault(k, []).append(f[k].astype(np.float32))
                    groups.setdefault(k, []).append(np.full(len(f[k]), i))
        gt, ggt = np.concatenate(data["gt"]), np.concatenate(groups["gt"])
        for n in nfes:
            key = f"nfe{n}"
            if key not in data:
                continue
            pr, gpr = np.concatenate(data[key]), np.concatenate(groups[key])
            fid = frechet_distance(pr.mean(0), np.cov(pr, rowvar=False), gt.mean(0), np.cov(gt, rowvar=False))
            m = min(len(pr), len(gt), args.kid_max)
            ia, ib = rng.choice(len(pr), m, replace=False), rng.choice(len(gt), m, replace=False)
            kid = kernel_distance_blocked(pr[ia], gt[ib], gpr[ia], ggt[ib])
            res["fid"][f"{c}/{key}"] = {"frames": len(pr), "fid": fid, "kid": kid}
            lines.append(f"| {c} | {n} | {len(pr)} | {fid:.2f} | {1e3 * kid:.2f} |")
    # seed spread
    if spreads:
        lines += ["", "## Seed spread (first anchors of every episode)", "",
                  "| ckpt | NFE | action spread arms (rad) | grippers | video latent spread (rel.) | "
                  "rmse to truth: per seed / of the seed mean | arm-choice flips across seeds (episodes, anchor 0) | "
                  "first-PC share | jerk / expert |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for c in ckpts:
            for n in nfes:
                rs = [r for r in spreads if r["ckpt"] == c and r["nfe"] == n]
                flips = [len({dl > dr for dl, dr in r["disp"]}) > 1 for r in rs if r["anchor_index"] == 0]
                v = {"arms": _mean([r["act_spread_arms"] for r in rs]), "grip": _mean([r["act_spread_grippers"] for r in rs]),
                     "video": _mean([r.get("video_lat_spread_rel") for r in rs]),
                     "per_seed": _mean([r["act_rmse_to_truth_per_seed"] for r in rs]),
                     "seed_mean": _mean([r["act_rmse_to_truth_mean_of_seeds"] for r in rs]),
                     "flip_frac": _mean([float(x) for x in flips]),
                     "pc1": _mean([r.get("first_pc_share") for r in rs]),
                     "jerk_ratio": _mean([r["jerk_mean"] / r["jerk_truth"] for r in rs if r.get("jerk_truth")])}
                res["spread"][f"{c}/nfe{n}"] = v
                lines.append(f"| {c} | {n} | {v['arms']:.4f} | {v['grip']:.4f} | {v['video']:.4f} | "
                             f"{v['per_seed']:.4f} / {v['seed_mean']:.4f} | {v['flip_frac']:.2f} | {v['pc1']:.2f} | "
                             f"{v['jerk_ratio']:.2f} |")
    # arm-choice test
    if choices:
        lines += ["", f"## Arm choice on {args.choice_task}, anchor 0", "",
                  "| ckpt | NFE | episodes | P(left) over seeds | episodes whose choice changes with the seed | "
                  "blend min/max (mean) | matches the expert's arm (majority over seeds) |", "|---|---|---|---|---|---|---|"]
        for c in ckpts:
            for n in nfes:
                rs = [r for r in choices if r["ckpt"] == c and r["nfe"] == n]
                left = [[dl > dr for dl, dr in r["disp"]] for r in rs]
                blend = [min(d) / max(max(d), 1e-9) for r in rs for d in r["disp"]]
                match = [(np.mean(l) > 0.5) == (r["truth_disp"][0] > r["truth_disp"][1]) for l, r in zip(left, rs)]
                v = {"episodes": len(rs), "p_left": _mean([np.mean(l) for l in left]),
                     "varies": _mean([float(0 < np.mean(l) < 1) for l in left]), "blend": _mean(blend),
                     "match_expert": _mean([float(x) for x in match])}
                res["choice"][f"{c}/nfe{n}"] = v
                lines.append(f"| {c} | {n} | {v['episodes']} | {v['p_left']:.2f} | {v['varies']:.2f} | {v['blend']:.3f} | "
                             f"{v['match_expert']:.2f} |")
    # per task (head LPIPS and action rmse)
    tasks = sorted({r["task"] for r in recs})
    lines += ["", "## Per task: head LPIPS (j=1..8) / action rmse", "",
              "| task | " + " | ".join(f"{c} NFE {n}" for c in ckpts for n in nfes) + " |",
              "|---|" + "---|" * (len(ckpts) * len(nfes))]
    for t in tasks:
        cells = []
        for c in ckpts:
            for n in nfes:
                rs = [r for r in recs if r["task"] == t and r["ckpt"] == c and r["nfe"] == n]
                v = (_mean([x for r in rs for x in r["head_lpips"][1:]]), _mean([r["act_rmse_arms"] for r in rs]))
                res["per_task"][f"{t}/{c}/nfe{n}"] = v
                cells.append(f"{v[0]:.3f} / {v[1]:.3f}")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "report.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--ckpt", required=True)
    r.add_argument("--stats", required=True)
    r.add_argument("--raw", required=True)
    r.add_argument("--tasks", required=True)
    r.add_argument("--configs", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--nfes", default="1,4")
    r.add_argument("--seed", type=int, default=42, help="noise seed of the scored sample (the sim eval's)")
    r.add_argument("--spread-anchors", type=int, default=3)
    r.add_argument("--spread-seeds", type=int, default=8)
    r.add_argument("--choice-task", default="click_bell_either")
    r.add_argument("--choice-seeds", type=int, default=32)
    r.add_argument("--max-episodes", type=int, default=None, help="smoke tests")
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.add_argument("--choice-task", default="click_bell_either")
    p.add_argument("--kid-max", type=int, default=6000, help="frames per side for KID (N x N kernels)")
    args = ap.parse_args()
    if args.cmd == "run":
        if args.max_episodes is not None:
            global list_episodes
            full = list_episodes
            list_episodes = lambda *a: full(*a)[:args.max_episodes]  # noqa: E731
        run(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
