#!/usr/bin/env python
"""Mean vs sample: how the noise seed moves one-step FM, multi-step FM and flow-map outputs.

Plan: faster-wams/notes/flowmap-sample-spread-tests.md (stage A). Same model loading and cached-clip
plumbing as scripts/flowmap_generation_eval.py (kept unchanged so its numbers stay reproducible).

Every sampler is the one loop  x <- x + (t - s) v(x, s, t)  over the nodes of
``model.flow_map.inference_nodes(K)``, full joint generation from noise with clean first-frame
anchors and the clip's text/proprio context:

  <model>-map:K    v(x, s, t): the flow-map jump (on a checkpoint with a zero jump input it is
                   identical to the Euler step, which is the first gate)
  <model>-euler:K  v(x, s, s): the FM tangent at s applied over (s, t) ("diagonal" of the map)

N seeds per clip are sampled in one batched forward; seed k of clip c is ``1000 * k + c`` and the
noise is drawn once per (clip, seed) and shared by every sampler and checkpoint, so comparisons
between samplers are paired on the same epsilon.

    # 1. choose clips (CPU; needs the raw dataset for the episode index)
    python scripts/flowmap_sample_spread.py select --bank BANK --tasks handover_block,... --clips-per-task 24
    # 2. sample one shard (GPU); shards split the tasks
    python scripts/flowmap_sample_spread.py sample --bank BANK --shard 0/4 --seeds 8 \
        --spec fm=checkpoints/released/.../step_048060.pt --spec lmd=runs/.../ema_0.995/step_001631.pt \
        --sampler fm-euler:1,2,4,32 --sampler lmd-map:1,2,4 --sampler lmd-euler:1,32 --decode-per-task 3
    # 3. tables and figures (CPU, matplotlib)
    python scripts/flowmap_sample_spread.py report --bank BANK --media MEDIA_DIR [--t50-dir DIR]
"""
import argparse
import datetime
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
STREAMS = ("video", "dino", "pointmap", "action")
GRIPPER_DIMS = (6, 13)          # RoboTwin 14-D joint targets: two 6-DoF arms + two grippers
PHASES = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Sampling (model-side; importable by the tests with a tiny model)
# ---------------------------------------------------------------------------------------------

def parse_sampler(spec):
    """'lmd-euler:1,32' -> ('lmd', 'euler', [1, 32])."""
    name, ks = spec.split(":")
    model, mode = name.rsplit("-", 1)
    if mode not in ("map", "euler"):
        raise ValueError(f"sampler mode must be map or euler: {spec!r}")
    return model, mode, [int(k) for k in ks.split(",")]


def clean_state(inputs):
    """The clip's clean streams; the video gets its first-frame anchor as in training."""
    clean = dict(video=inputs["input_latents"], dino=inputs["dino_features"],
                 pointmap=inputs["pointmap_raw"], action=inputs["action"])
    if inputs.get("first_frame_latents") is not None:
        clean["video"] = torch.cat((inputs["first_frame_latents"], clean["video"][:, :, 1:]), dim=2)
    return clean


def expand_inputs(inputs, n):
    """Repeat every batched tensor n times along the batch axis (clip-major: c0 s0, c0 s1, ...)."""
    out = {}
    for key, value in inputs.items():
        if torch.is_tensor(value) and value.ndim >= 1:
            out[key] = value.repeat_interleave(n, dim=0)
        else:
            out[key] = value
    return out


def make_noise(clean, active, seeds, device):
    """Initial state at sigma = 1 for a list of seeds (one per batch row): standard normal, with the
    clean anchor frame in slot 0 of every non-action stream. Drawn per seed in STREAMS order."""
    rows = {name: [] for name in active}
    for row, seed in enumerate(seeds):
        gen = torch.Generator(device=device).manual_seed(int(seed))
        for name in active:
            data = clean[name][row:row + 1].float()
            noise = torch.randn(data.shape, generator=gen, device=device, dtype=torch.float32)
            if name != "action":
                noise = torch.cat((data[:, :, :1], noise[:, :, 1:]), dim=2)
            rows[name].append(noise)
    return {name: torch.cat(v, dim=0) for name, v in rows.items()}


@torch.no_grad()
def sample_paths(model, inputs, noise, steps, diagonal, active, shift=None):
    """Run ``steps`` jumps from ``noise`` (batch rows = clips x seeds). ``diagonal``: query the
    network at t = s (FM tangent) and apply it over (s, t). Returns the final state per stream."""
    from flexpi.models.helpers.flowmap import affine_flow_map
    from flexpi.models.helpers.flowmap_training import predict_streams
    if "_proprio_fp" in inputs and inputs["_proprio_fp"] != proprio_fingerprint(model):
        raise RuntimeError("inputs were built under another proprio encoder: call build_inputs after load_checkpoint")
    clean = clean_state(inputs)
    x = {name: noise[name].clone() for name in active}
    b = x["action"].shape[0]
    device = x["action"].device
    nodes = model.flow_map.inference_nodes(steps, device, shift)
    use_autocast = device.type == "cuda"
    for i in range(steps):
        s = nodes[i].expand(b).contiguous()
        t = nodes[i + 1].expand(b).contiguous()
        full = dict(clean)
        full.update(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
            v = predict_streams(model, full, s, s if diagonal else t, inputs["context"], inputs["context_mask"],
                                inputs["fuse_vae_embedding_in_latents"], active)
        x = {name: affine_flow_map(x[name], v[name].float(), s, t) for name in active}
    return x


def proprio_fingerprint(model):
    enc = getattr(model, "proprio_encoder", None)
    return None if enc is None else float(enc.weight.detach().float().sum())


def build_inputs(model, batch):
    """``model.build_inputs`` for the checkpoint loaded NOW. Call it after every ``load_checkpoint``: the proprio
    token it appends to the context comes from ``model.proprio_encoder``, which the checkpoint replaces. The inputs
    carry a fingerprint of that encoder; ``sample_paths`` refuses them under another one."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(model.device).type == "cuda"):
        inputs = model.build_inputs(batch)
    inputs["_proprio_fp"] = proprio_fingerprint(model)
    return inputs


def zero_jump_input(model):
    """Payloads without jump-input weights (the FM release) must not inherit a previous load's."""
    for expert in (model.video_expert, model.action_expert):
        delta = getattr(expert, "time_embedding_delta", None)
        if delta is not None:
            torch.nn.init.zeros_(delta[-1].weight)
            torch.nn.init.zeros_(delta[-1].bias)


def jump_input_is_zero(model):
    return all(float(e.time_embedding_delta[-1].weight.abs().max()) == 0
               for e in (model.video_expert, model.action_expert))


# ---------------------------------------------------------------------------------------------
# Metrics (numpy; importable by the tests)
# ---------------------------------------------------------------------------------------------

def rms(x, axis=None):
    return float(np.sqrt(np.mean(np.square(x), axis=axis))) if axis is None else np.sqrt(np.mean(np.square(x), axis=axis))


def pairwise_rms(samples):
    """RMS distance over all pairs of the N samples (per-coordinate RMS, not a norm)."""
    n = samples.shape[0]
    if n < 2:
        return 0.0
    flat = samples.reshape(n, -1).astype(np.float64)
    d = []
    for i in range(n):
        for j in range(i + 1, n):
            d.append(np.mean(np.square(flat[i] - flat[j])))
    return float(np.sqrt(np.mean(d)))


def energy_score(samples, truth):
    """E|X - y| - 1/2 E|X - X'| with RMS distances (proper scoring rule; a blurry mean does not win)."""
    n = samples.shape[0]
    flat = samples.reshape(n, -1).astype(np.float64)
    y = truth.reshape(-1).astype(np.float64)
    term1 = np.mean([np.sqrt(np.mean(np.square(f - y))) for f in flat])
    if n < 2:
        return float(term1)
    term2 = np.mean([np.sqrt(np.mean(np.square(flat[i] - flat[j]))) for i in range(n) for j in range(i + 1, n)])
    return float(term1 - 0.5 * term2)


def effective_rank(samples):
    """Variance fractions of the top 1, 2, 3 principal components of the N samples around their mean,
    and the participation-ratio effective rank (sum λ)^2 / sum λ^2."""
    n = samples.shape[0]
    flat = samples.reshape(n, -1).astype(np.float64)
    centred = flat - flat.mean(0, keepdims=True)
    sv = np.linalg.svd(centred, compute_uv=False)
    lam = sv ** 2
    total = lam.sum()
    if total <= 0:
        return dict(top1=1.0, top2=1.0, top3=1.0, pr=1.0)
    frac = np.cumsum(lam) / total
    return dict(top1=float(frac[0]), top2=float(frac[min(1, len(frac) - 1)]), top3=float(frac[min(2, len(frac) - 1)]),
                pr=float(total ** 2 / np.sum(lam ** 2)))


def jerk(chunk):
    """RMS second difference along the time axis of a [T, D] (or [N, T, D]) chunk."""
    d2 = np.diff(chunk.astype(np.float64), n=2, axis=-2)
    return float(np.sqrt(np.mean(np.square(d2))))


def action_metrics(samples, truth, valid=None):
    """All per-clip action metrics of one sampler. samples [N,T,D], truth [T,D]; valid [T] bool."""
    if valid is not None:
        samples = samples[:, valid]
        truth = truth[valid]
    n = samples.shape[0]
    mean = samples.mean(0)
    per_sample_rmse = np.array([rms(s - truth) for s in samples])
    out = dict(
        spread=pairwise_rms(samples),
        energy=energy_score(samples, truth),
        rmse=float(per_sample_rmse.mean()),
        rmse_mean=rms(mean - truth),
        rmse_best=float(per_sample_rmse.min()),
        rmse_worst=float(per_sample_rmse.max()),
        spread_gripper=pairwise_rms(samples[..., list(GRIPPER_DIMS)]) if samples.shape[-1] > max(GRIPPER_DIMS) else float("nan"),
        jerk=float(np.mean([jerk(s) for s in samples])),
        jerk_truth=jerk(truth),
        spread_per_step=[pairwise_rms(samples[:, k:k + 1]) for k in range(samples.shape[1])],
        spread_per_dim=[pairwise_rms(samples[..., d:d + 1]) for d in range(samples.shape[-1])],
    )
    out.update({f"rank_{k}": v for k, v in effective_rank(samples).items()})
    return out


def video_metrics(samples, truth):
    """Latent-space video metrics on the future frames (slot 0 is the clean anchor). [N,C,T,H,W]."""
    fut, y = samples[:, :, 1:].astype(np.float32), truth[:, 1:].astype(np.float32)
    per = np.array([rms(s - y) for s in fut])
    return dict(spread=pairwise_rms(fut), energy=energy_score(fut, y), rmse=float(per.mean()),
                rmse_mean=rms(fut.mean(0) - y), rmse_best=float(per.min()))


def bf16_bits(t):
    return t.detach().to(torch.bfloat16).view(torch.int16).cpu().numpy()


def from_bf16_bits(a):
    return torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16)


# ---------------------------------------------------------------------------------------------
# select: clips per task, stratified over the episode
# ---------------------------------------------------------------------------------------------

def task_blocks():
    m = json.loads((REPO / "src/flexpi/datasets/task_episode_map.json").read_text())
    return {name: (int(v["episode_start"]), int(v["episode_end"])) for name, v in m["tasks"].items()}


def stratified_pick(frac, n_per_task, rng, phases=PHASES):
    """Indices into ``frac`` (episode phase of each candidate window): n_per_task / len(phases) per bin,
    topped up from the other bins when one is short. Deterministic given ``rng``."""
    per_bin = n_per_task // len(phases)
    chosen, leftovers = [], []
    for lo, hi in phases:
        cand = np.flatnonzero((frac >= lo) & (frac < hi))
        cand = rng.permutation(cand)
        chosen += cand[:per_bin].tolist()
        leftovers += cand[per_bin:].tolist()
    short = n_per_task - len(chosen)
    if short > 0:
        chosen += rng.permutation(np.array(leftovers, dtype=np.int64))[:short].tolist()
    return sorted(chosen)


def select(args):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from flexpi.datasets.latent_cache import LatentCache
    from flexpi.utils.config_resolvers import register_default_resolvers
    register_default_resolvers()
    bank = Path(args.bank)
    bank.mkdir(parents=True, exist_ok=True)
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
        cfg = compose(config_name=args.config_name)
    t0 = time.perf_counter()
    raw = instantiate(cfg.data.train)
    idx = raw.lerobot_dataset.episode_data_index
    ep_from = np.asarray(idx["from"], dtype=np.int64)
    ep_to = np.asarray(idx["to"], dtype=np.int64)
    log(f"raw dataset: {len(raw)} frames, {len(ep_from)} episodes ({time.perf_counter() - t0:.0f}s)")
    cache = LatentCache.open(args.cache)
    windows = np.asarray(cache.array("windows"), dtype=np.int64)
    ready = np.asarray(cache.ready()).astype(bool)
    episode = np.searchsorted(ep_to, windows, side="right")
    frame = windows - ep_from[episode]
    ep_len = ep_to[episode] - ep_from[episode]
    horizon = int(cfg.data.train.num_frames) - 1
    no_pad = frame + horizon <= ep_len - 1          # the 33-frame window lies inside the episode
    blocks = task_blocks()
    rng = np.random.default_rng(args.clip_seed)
    clips = []
    for task in args.tasks.split(","):
        lo, hi = blocks[task]
        mask = ready & no_pad & (episode >= lo) & (episode <= hi)
        cand = np.flatnonzero(mask)
        frac = frame[cand] / np.maximum(ep_len[cand], 1)
        pick = stratified_pick(frac, args.clips_per_task, rng)
        for p in pick:
            w = int(cand[p])
            clips.append(dict(clip_id=len(clips), task=task, window=w, raw_index=int(windows[w]),
                              episode=int(episode[w]), frame=int(frame[w]), episode_len=int(ep_len[w]),
                              phase=float(frac[p]), prompt=bytes(cache.array("prompt")[w]).decode("utf-8").rstrip("\x00")))
        log(f"{task}: {len(cand)} candidate windows, picked {len(pick)}")
    manifest = dict(created=datetime.datetime.now().isoformat(), cache=str(args.cache), config=args.config_name,
                    tasks=args.tasks.split(","), clips_per_task=args.clips_per_task, clip_seed=args.clip_seed,
                    horizon=horizon, phases=PHASES, clips=clips)
    (bank / "clips.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"wrote {bank / 'clips.json'} ({len(clips)} clips)")


# ---------------------------------------------------------------------------------------------
# sample: one shard of tasks, all samplers x N seeds, bank + decoded video grids
# ---------------------------------------------------------------------------------------------

def shard_tasks(tasks, shard):
    i, n = (int(x) for x in shard.split("/"))
    return [t for k, t in enumerate(tasks) if k % n == i]


def head_slot(model):
    layout = getattr(model, "_layout", None)
    keys = getattr(model, "_slot_key_map", {}) or {}
    if layout is None:
        return None
    return next((sl for sl in layout.slots if keys.get(sl.key) == "cam_high"), layout.slots[0])


def decode_head(model, latents, slot):
    """[C,T,h,w] latents -> list of head-camera uint8 frames [H,W,3]."""
    frames = model._decode_latents(latents[None].to(device=model.device, dtype=model.torch_dtype))
    out = []
    for f in frames:
        a = np.asarray(f)
        if slot is not None:
            a = a[slot.top:slot.top + slot.h, slot.left:slot.left + slot.w]
        out.append(a)
    return out


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def write_grid_video(path, rows, col_labels, row_labels, fps=2.0, scale=0.5):
    """rows: list (per row) of list (per column) of frame lists; one mp4 grid with labels."""
    import cv2
    n_t = len(rows[0][0])
    cell_h, cell_w = rows[0][0][0].shape[:2]
    ch, cw = int(cell_h * scale), int(cell_w * scale)
    label_w, header_h, gap = 150, 22, 3
    H = header_h + len(rows) * (ch + gap)
    W = label_w + len(col_labels) * (cw + gap)
    frames = []
    for t in range(n_t):
        canvas = np.full((H, W, 3), 255, dtype=np.uint8)
        for j, lab in enumerate(col_labels):
            x = label_w + j * (cw + gap)
            cv2.putText(canvas, lab, (x + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        for i, (row, lab) in enumerate(zip(rows, row_labels)):
            y = header_h + i * (ch + gap)
            cv2.putText(canvas, lab, (2, y + ch // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            for j, clip in enumerate(row):
                if clip is None:
                    continue
                x = label_w + j * (cw + gap)
                f = cv2.resize(clip[min(t, len(clip) - 1)], (cw, ch), interpolation=cv2.INTER_AREA)
                canvas[y:y + ch, x:x + cw] = f
        cv2.putText(canvas, f"frame {t}/{n_t - 1}", (W - 90, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        frames.append(canvas)
    H2, W2 = H - H % 2, W - W % 2        # yuv420p needs even dimensions
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                             "-video_size", f"{W2}x{H2}", "-framerate", f"{fps:g}", "-i", "-",
                             "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f[:H2, :W2]).tobytes())
    proc.stdin.close()
    proc.wait()
    sheet = np.concatenate([frames[t] for t in sorted({0, n_t // 2, n_t - 1})], axis=0)
    cv2.imwrite(str(Path(path).with_suffix(".png")), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def sample(args):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from torch.utils.data import default_collate
    from flexpi.datasets.latent_cache import CachedLatentDataset
    from flexpi.utils import misc
    from flexpi.utils.config_resolvers import register_default_resolvers
    register_default_resolvers()
    bank = Path(args.bank)
    manifest = json.loads((bank / "clips.json").read_text())
    tasks = shard_tasks(manifest["tasks"], args.shard)
    clips = [c for c in manifest["clips"] if c["task"] in tasks]
    shard_dir = bank / f"shard_{args.shard.replace('/', 'of')}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    specs = dict(s.split("=", 1) for s in args.spec)
    samplers = [parse_sampler(s) for s in args.sampler]
    for model_name, _, _ in samplers:
        if model_name not in specs:
            raise ValueError(f"sampler names model {model_name!r}; give --spec {model_name}=CKPT")
    log(f"shard {args.shard}: tasks {tasks}, {len(clips)} clips, {args.seeds} seeds, samplers {args.sampler}")

    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
        cfg = compose(config_name=manifest["config"])
    misc.register_work_dir(shard_dir)
    torch.manual_seed(0)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda",
                        skip_dit_load_from_pretrain=True, load_text_encoder=False)
    model.eval().requires_grad_(False)
    raw = instantiate(cfg.data.train)
    cached = CachedLatentDataset(manifest["cache"], raw, require_complete=False)
    active = tuple(n for n in STREAMS if n in model.flow_map.streams)
    shift = model.flow_map.schedule_shift
    log(f"model ready; active streams {active}; schedule shift {shift}")

    # Collated clip batches (cache read once). Inputs are built per checkpoint, AFTER its load: build_inputs
    # appends the proprio token made by model.proprio_encoder, which is part of every checkpoint. Built before the
    # load, the token comes from the untrained encoder and the model never sees the joint state (job 28805308).
    collated = []
    for start in range(0, len(clips), args.clips_per_batch):
        group = clips[start:start + args.clips_per_batch]
        collated.append((group, default_collate([cached[c["window"]] for c in group])))
    results = {c["clip_id"]: {} for c in clips}       # clip -> sampler key -> dict(action=..., video=...)

    # Sample: load each checkpoint once, run its samplers over all batches.
    for model_name in specs:
        t0 = time.perf_counter()
        zero_jump_input(model)
        model.load_checkpoint(specs[model_name], optimizer=None, strict_shape=True)
        model.eval().requires_grad_(False)
        zero = jump_input_is_zero(model)
        log(f"{model_name}: loaded {specs[model_name]} in {time.perf_counter() - t0:.0f}s (jump input zero: {zero})")
        my_samplers = [(m, mode, ks) for m, mode, ks in samplers if m == model_name]
        batches = [(group, build_inputs(model, batch)) for group, batch in collated]
        for group, inputs in batches:
            seeds = [1000 * k + c["clip_id"] for c in group for k in range(args.seeds)]
            big = expand_inputs(inputs, args.seeds)
            clean = clean_state(big)
            noise = make_noise(clean, active, seeds, model.device)
            for _, mode, ks in my_samplers:
                for k_steps in ks:
                    t1 = time.perf_counter()
                    x = sample_paths(model, big, noise, k_steps, diagonal=(mode == "euler"), active=active, shift=shift)
                    key = f"{model_name}-{mode}:{k_steps}"
                    for i, c in enumerate(group):
                        sl = slice(i * args.seeds, (i + 1) * args.seeds)
                        results[c["clip_id"]][key] = dict(
                            action=x["action"][sl].float().cpu().numpy(),
                            video=bf16_bits(x["video"][sl]) if "video" in x else None)
                    log(f"  {key}: batch of {len(group)} clips x {args.seeds} seeds in {time.perf_counter() - t1:.1f}s")
        torch.cuda.synchronize()
        log(f"{model_name} done; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    # Bank: one npz per clip. ``batches`` holds the last checkpoint's inputs; the targets written here (actions,
    # video latents, pad masks) do not depend on the proprio token, so any checkpoint's build gives the same.
    for group, inputs in batches:
        clean = clean_state(inputs)
        for i, c in enumerate(group):
            arrays = dict(gt_action=inputs["action"][i].float().cpu().numpy(),
                          gt_video=bf16_bits(clean["video"][i]),
                          action_is_pad=inputs["action_is_pad"][i].cpu().numpy() if inputs.get("action_is_pad") is not None
                          else np.zeros(inputs["action"].shape[1], dtype=bool))
            for key, val in results[c["clip_id"]].items():
                arrays[f"act__{key}"] = val["action"]
                if val["video"] is not None:
                    arrays[f"vid__{key}"] = val["video"]
            np.savez_compressed(shard_dir / f"clip_{c['clip_id']:04d}.npz", **arrays)
    sampler_keys = sorted({k for r in results.values() for k in r})
    (shard_dir / "shard.json").write_text(json.dumps(dict(
        shard=args.shard, tasks=tasks, clips=[c["clip_id"] for c in clips], seeds=args.seeds, specs=specs,
        samplers=sampler_keys, active_streams=active, schedule_shift=shift,
        git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        created=datetime.datetime.now().isoformat()), indent=1) + "\n")
    log(f"bank written to {shard_dir}")

    # Pixel-space metrics (flowmap_core.video_metrics) on decoded head-camera frames, every clip, a few samplers:
    # PSNR / SSIM / LPIPS of each seed and of the seed mean against the truth and between seeds; Inception
    # features of every decoded clip for FID / KID in the report (pooled over shards). FVD needs 16 predicted
    # frames; a FlexPi chunk has 8, so it is not computed here.
    if args.pixel_seeds > 0 and "video" in active:
        from flowmap_core import video_metrics as vm
        pix_samplers = [k for k in args.pixel_samplers.split(",") if k in sampler_keys]
        frame_metrics = vm.FrameMetrics(model.device, ssim=True, lpips=True)
        detectors = vm.Detectors(model.device, fid=True, fvd=False)
        slot = head_slot(model)
        pix_dir = shard_dir / "pixel"
        pix_dir.mkdir(exist_ok=True)
        per_clip, feats = {}, {"gt": {}}
        t0 = time.perf_counter()
        for c in clips:
            cid = c["clip_id"]
            z = np.load(shard_dir / f"clip_{cid:04d}.npz")
            gt = np.stack(decode_head(model, from_bf16_bits(z["gt_video"]), slot))[1:]     # predicted frames only
            feats["gt"][f"c{cid}"] = detectors.frame_features(gt)
            rec = {}
            for key in pix_samplers:
                lat = from_bf16_bits(z[f"vid__{key}"])
                mean = np.stack(decode_head(model, lat.float().mean(0), slot))[1:]
                seeds_dec = [np.stack(decode_head(model, lat[k], slot))[1:] for k in range(min(args.pixel_seeds, lat.shape[0]))]
                rec[key] = dict(
                    mean_vs_gt=frame_metrics.means(mean, gt),
                    seed_vs_gt=[frame_metrics.means(s, gt) for s in seeds_dec],
                    seed_vs_seed=[frame_metrics.means(seeds_dec[i], seeds_dec[j])
                                  for i in range(len(seeds_dec)) for j in range(i + 1, len(seeds_dec))])
                feats.setdefault(f"{key}|mean", {})[f"c{cid}"] = detectors.frame_features(mean)
                for k, s in enumerate(seeds_dec):
                    feats.setdefault(f"{key}|seed{k}", {})[f"c{cid}"] = detectors.frame_features(s)
            per_clip[cid] = dict(task=c["task"], metrics=rec)
        (pix_dir / "frame_metrics.json").write_text(json.dumps(per_clip) + "\n")
        for name, d in feats.items():
            vm.save(pix_dir / f"features_{name.replace('|', '_').replace(':', '-')}.npz", d)
        log(f"pixel metrics for {len(clips)} clips x {pix_samplers} in {time.perf_counter() - t0:.0f}s")

    # Decode head-camera videos for a few clips per task: top / median / bottom action spread.
    if args.decode_per_task > 0 and "video" in active:
        ref_key = args.decode_rank_sampler if args.decode_rank_sampler in sampler_keys else sampler_keys[0]
        rows_keys = [k for k in args.decode_samplers.split(",") if k in sampler_keys]
        slot = head_slot(model)
        vid_dir = shard_dir / "videos"
        vid_dir.mkdir(exist_ok=True)
        pixel = {}
        by_task = {}
        for c in clips:
            by_task.setdefault(c["task"], []).append(c)
        for task, group in by_task.items():
            spread = np.array([pairwise_rms(results[c["clip_id"]][ref_key]["action"]) for c in group])
            order = np.argsort(spread)
            picks = sorted({int(order[-1]), int(order[len(order) // 2]), int(order[0])})[:args.decode_per_task]
            for p in picks:
                c = group[p]
                clip_npz = np.load(shard_dir / f"clip_{c['clip_id']:04d}.npz")
                gt = decode_head(model, from_bf16_bits(clip_npz["gt_video"]), slot)
                grid, labels, pix = [], [], {}
                for key in rows_keys:
                    lat = from_bf16_bits(clip_npz[f"vid__{key}"])        # [N,C,T,h,w]
                    cells = [gt, decode_head(model, lat.float().mean(0), slot)]
                    cells += [decode_head(model, lat[k], slot) for k in range(min(args.decode_seeds, lat.shape[0]))]
                    grid.append(cells)
                    labels.append(key)
                    fut = slice(1, None)
                    pix[key] = dict(
                        psnr_mean_vs_gt=float(np.mean([psnr(a, b) for a, b in zip(cells[1][fut], gt[fut])])),
                        psnr_seed_vs_gt=[float(np.mean([psnr(a, b) for a, b in zip(s[fut], gt[fut])])) for s in cells[2:]],
                        psnr_seed_vs_seed=[float(np.mean([psnr(a, b) for a, b in zip(cells[i][fut], cells[j][fut])]))
                                           for i in range(2, len(cells)) for j in range(i + 1, len(cells))])
                name = f"{task}_clip{c['clip_id']:04d}_ep{c['episode']}_f{c['frame']}_spread{spread[p]:.3f}"
                write_grid_video(vid_dir / f"{name}.mp4", grid, ["ground truth", "seed mean"] +
                                 [f"seed {k}" for k in range(args.decode_seeds)], labels)
                pixel[c["clip_id"]] = dict(name=name, task=task, ref_spread=float(spread[p]), pixel=pix)
                log(f"  video {name}")
        (shard_dir / "videos" / "pixel_metrics.json").write_text(json.dumps(pixel, indent=1) + "\n")
    log("shard done")


# ---------------------------------------------------------------------------------------------
# report: tables and figures from the bank (CPU)
# ---------------------------------------------------------------------------------------------

def load_bank(bank):
    bank = Path(bank)
    manifest = json.loads((bank / "clips.json").read_text())
    clips = {c["clip_id"]: c for c in manifest["clips"]}
    shards = sorted(bank.glob("shard_*/shard.json"))
    records, seeds, samplers = [], None, set()
    for sj in shards:
        info = json.loads(sj.read_text())
        seeds = info["seeds"]
        samplers.update(info["samplers"])
        for cid in info["clips"]:
            f = sj.parent / f"clip_{cid:04d}.npz"
            if f.exists():
                records.append((clips[cid], f))
    return manifest, records, seeds, sorted(samplers, key=sampler_sort_key)


def sampler_sort_key(key):
    model, rest = key.rsplit("-", 1)
    mode, k = rest.split(":")
    return (model, mode, int(k))


def compute_metrics(records, samplers):
    """Per clip x sampler metrics (list of flat dicts) plus paired distances between samplers."""
    rows = []
    for clip, f in records:
        z = np.load(f)
        valid = ~z["action_is_pad"].astype(bool)
        gt_a, gt_v = z["gt_action"], from_bf16_bits(z["gt_video"]).float().numpy()
        acts = {k: z[f"act__{k}"] for k in samplers if f"act__{k}" in z}
        for key, a in acts.items():
            m = dict(clip_id=clip["clip_id"], task=clip["task"], phase=clip["phase"], frame=clip["frame"],
                     episode=clip["episode"], sampler=key)
            am = action_metrics(a, gt_a, valid)
            m.update({f"act_{k}": v for k, v in am.items()})
            if f"vid__{key}" in z:
                vm = video_metrics(from_bf16_bits(z[f"vid__{key}"]).float().numpy(), gt_v)
                m.update({f"vid_{k}": v for k, v in vm.items()})
            # paired distances to the other samplers on the same seeds
            for other, b in acts.items():
                if other != key:
                    m[f"pair_{other}"] = rms(a[:, valid] - b[:, valid])
            rows.append(m)
    return rows


def aggregate(rows, by, fields):
    """Mean and s.e.m. of ``fields`` grouped by the tuple of ``by`` keys."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    out = {}
    for g, rs in groups.items():
        agg = dict(n=len(rs))
        for fld in fields:
            v = np.array([r[fld] for r in rs if fld in r and r[fld] is not None and np.isfinite(r[fld])], dtype=np.float64)
            agg[fld] = (float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")) if len(v) else (float("nan"), float("nan"))
        out[g] = agg
    return out


def md_table(header, lines):
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join("| " + " | ".join(l) + " |" for l in lines) + "\n"


def fmt(ms, digits=3):
    m, s = ms
    return "nan" if not np.isfinite(m) else (f"{m:.{digits}f} ± {s:.{digits}f}" if np.isfinite(s) else f"{m:.{digits}f}")


def load_t50_gap(t50_dir):
    """LMD NFE1 - FM NFE1 success per task (mean of clean and randomized) from the 50-task summaries."""
    import csv
    t50 = Path(t50_dir)
    fm = t50 / "step_048060/fm_release_s48060_t50e50_nfe1/summary.csv"
    lmd = t50 / "flowmap_fulljoint_robotwin_lmd_grid_s42_20260926/lmdgrid_s1631_ema995_t50e50_nfe1/summary.csv"
    if not (fm.exists() and lmd.exists()):
        return None
    def load(p):
        out = {}
        for r in csv.DictReader(open(p)):
            try:
                out[r["task_name"]] = (float(r["clean_success_rate"]) + float(r["random_success_rate"])) / 2
            except (TypeError, ValueError):
                pass
        return out
    a, b = load(fm), load(lmd)
    return {t: dict(fm1=a[t], lmd1=b[t], gap=b[t] - a[t]) for t in a if t in b}


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.correlation), float(r.pvalue)


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifest, records, seeds, samplers = load_bank(args.bank)
    media = Path(args.media)
    (media / "figures").mkdir(parents=True, exist_ok=True)
    rows = compute_metrics(records, samplers)
    log(f"{len(records)} clips, {len(samplers)} samplers, {seeds} seeds: {len(rows)} rows")
    import csv
    keys = sorted({k for r in rows for k in r if not isinstance(r[k], list)})
    with open(media / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    fields = ["act_spread", "act_energy", "act_rmse", "act_rmse_mean", "act_rmse_best", "act_spread_gripper",
              "act_rank_top1", "act_rank_pr", "act_jerk", "act_jerk_truth", "vid_spread", "vid_energy", "vid_rmse", "vid_rmse_mean"]
    tasks = manifest["tasks"]
    md = [f"# Sample spread report ({datetime.datetime.now():%Y-%m-%d %H:%M})\n",
          f"Bank `{args.bank}`: {len(records)} clips over {len(tasks)} tasks, {seeds} seeds per clip, "
          f"{manifest['clips_per_task']} clips per task stratified over 4 episode phases; training cache "
          f"`{manifest['cache']}`, config `{manifest['config']}`. Actions z-scored (dataset stats); video in Wan-VAE latent "
          f"units, future frames only. Spread = RMS pairwise distance between seeds; energy = E|X−y| − ½E|X−X′|; "
          f"rmse_mean = error of the seed mean; rmse_best = nearest seed (best-of-N oracle); rank_top1 = variance fraction "
          f"of the first PC of the seeds; rank_pr = participation-ratio rank; jerk = RMS second difference along the chunk.\n"]

    # Overall table per sampler
    overall = aggregate(rows, ["sampler"], fields)
    md.append("## All clips, per sampler\n")
    hdr = ["sampler", "n"] + fields
    md.append(md_table(hdr, [[s, str(overall[(s,)]["n"])] + [fmt(overall[(s,)][f]) for f in fields] for s in samplers if (s,) in overall]))

    # Hypothesis ratios
    def mean_of(sampler, fld):
        return overall[(sampler,)][fld][0] if (sampler,) in overall and fld in overall[(sampler,)] else float("nan")
    ref = next((s for s in samplers if s.endswith("-euler:32") and s.startswith("fm")), None)
    md.append("## Hypothesis read-outs (all clips)\n")
    lines = []
    if ref:
        for s in samplers:
            if s == ref:
                continue
            lines.append([s, f"{mean_of(s, 'act_spread') / mean_of(ref, 'act_spread'):.2f}",
                          f"{mean_of(s, 'vid_spread') / mean_of(ref, 'vid_spread'):.2f}" if np.isfinite(mean_of(s, 'vid_spread')) else "-",
                          f"{mean_of(s, 'act_rank_top1'):.2f}", f"{mean_of(s, 'act_jerk') / mean_of(s, 'act_jerk_truth'):.2f}",
                          f"{mean_of(s, 'act_rmse_best') / mean_of(s, 'act_rmse'):.2f}"])
        md.append(f"Reference sampler: `{ref}`. Columns: action spread / reference spread; video spread / reference; "
                  "first-PC variance fraction (1 = one direction of variation); jerk / ground-truth jerk (≫1 = jitter); "
                  "best-of-N rmse / mean rmse (how much a perfect selector would gain).\n")
        md.append(md_table(["sampler", "act spread ratio", "vid spread ratio", "rank top1", "jerk ratio", "best/mean rmse"], lines))
    # paired distances
    pair_fields = sorted({k for r in rows for k in r if k.startswith("pair_")})
    if pair_fields:
        md.append("Paired distance between samplers on the same noise (RMS, z-scored action units):\n")
        pa = aggregate(rows, ["sampler"], pair_fields)
        md.append(md_table(["sampler"] + [p[5:] for p in pair_fields],
                           [[s] + [fmt(pa[(s,)][p]) if p in pa[(s,)] and np.isfinite(pa[(s,)][p][0]) else "-" for p in pair_fields]
                            for s in samplers if (s,) in pa]))

    # Per task x sampler
    per_task = aggregate(rows, ["task", "sampler"], fields)
    md.append("## Per task\n")
    short = ["act_spread", "act_energy", "act_rmse", "act_rmse_mean", "act_rmse_best", "act_spread_gripper", "act_rank_top1", "vid_spread", "vid_rmse"]
    for task in tasks:
        md.append(f"### {task}\n")
        md.append(md_table(["sampler"] + short, [[s] + [fmt(per_task[(task, s)][f]) for f in short]
                                                  for s in samplers if (task, s) in per_task]))
    # Per phase
    for r in rows:
        r["phase_bin"] = min(int(r["phase"] * 4), 3)
    per_phase = aggregate(rows, ["phase_bin", "sampler"], ["act_spread", "act_rmse", "vid_spread"])
    md.append("## Per episode phase (quarters of the episode)\n")
    md.append(md_table(["sampler"] + [f"Q{q + 1} spread" for q in range(4)] + [f"Q{q + 1} rmse" for q in range(4)],
                       [[s] + [fmt(per_phase[(q, s)]["act_spread"]) if (q, s) in per_phase else "-" for q in range(4)]
                        + [fmt(per_phase[(q, s)]["act_rmse"]) if (q, s) in per_phase else "-" for q in range(4)] for s in samplers]))

    # H3b: per-task reference spread vs the 50-task NFE-1 gap
    gap = load_t50_gap(args.t50_dir) if args.t50_dir else None
    if gap and ref:
        xs, ys, names = [], [], []
        for task in tasks:
            if task in gap and (task, ref) in per_task:
                xs.append(per_task[(task, ref)]["act_spread"][0]); ys.append(gap[task]["gap"]); names.append(task)
        if len(xs) >= 4:
            try:
                rho, p = spearman(xs, ys)
                md.append(f"## H3b: per-task `{ref}` action spread vs (LMD NFE1 − FM NFE1) success on 50 tasks\n\n"
                          f"Spearman ρ = {rho:.2f} (p = {p:.2g}) over {len(xs)} tasks.\n")
            except Exception as exc:   # scipy missing
                md.append(f"## H3b\n\n(no correlation: {exc})\n")
            md.append(md_table(["task", f"{ref} spread", "FM NFE1", "LMD NFE1", "gap"],
                               [[n, f"{x:.3f}", f"{gap[n]['fm1']:.2f}", f"{gap[n]['lmd1']:.2f}", f"{gap[n]['gap']:+.2f}"]
                                for n, x in sorted(zip(names, xs), key=lambda t: -t[1])]))
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(xs, ys)
            for n, x, y in zip(names, xs, ys):
                ax.annotate(n, (x, y), fontsize=6)
            ax.set_xlabel(f"{ref} action spread (per task)"); ax.set_ylabel("LMD NFE1 − FM NFE1 success")
            fig.tight_layout(); fig.savefig(media / "figures" / "h3b_spread_vs_gap.png", dpi=200); plt.close(fig)

    # Figures: spread per sampler per task; per-step spread; per-dim spread
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(tasks)), 4))
    width = 0.8 / len(samplers)
    for i, s in enumerate(samplers):
        vals = [per_task[(t, s)]["act_spread"][0] if (t, s) in per_task else np.nan for t in tasks]
        errs = [per_task[(t, s)]["act_spread"][1] if (t, s) in per_task else np.nan for t in tasks]
        ax.bar(np.arange(len(tasks)) + i * width, vals, width, yerr=errs, label=s, color=colors[i % 10])
    ax.set_xticks(np.arange(len(tasks)) + 0.4); ax.set_xticklabels(tasks, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("action spread (RMS pairwise, z-scored)"); ax.legend(fontsize=6, ncol=3)
    fig.tight_layout(); fig.savefig(media / "figures" / "action_spread_per_task.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, s in enumerate(samplers):
        per_step = np.mean([r["act_spread_per_step"] for r in rows if r["sampler"] == s], axis=0)
        per_dim = np.mean([r["act_spread_per_dim"] for r in rows if r["sampler"] == s], axis=0)
        axes[0].plot(per_step, label=s, color=colors[i % 10]); axes[1].plot(per_dim, "o-", label=s, color=colors[i % 10])
    axes[0].set_xlabel("action step in the chunk"); axes[0].set_ylabel("spread"); axes[0].legend(fontsize=6)
    axes[1].set_xlabel("joint (6, 13 = grippers)"); axes[1].set_ylabel("spread")
    fig.tight_layout(); fig.savefig(media / "figures" / "action_spread_per_step_dim.png", dpi=200); plt.close(fig)

    # Per-clip action figures and PCA bundles for the decoded clips
    decoded = {}
    for pm in Path(args.bank).glob("shard_*/videos/pixel_metrics.json"):
        decoded.update(json.loads(pm.read_text()))
    plot_samplers = [s for s in args.plot_samplers.split(",") if s in samplers]
    for clip, f in records:
        cid = str(clip["clip_id"])
        if cid not in decoded:
            continue
        z = np.load(f)
        gt = z["gt_action"]
        T, D = gt.shape
        fig, axes = plt.subplots(D, len(plot_samplers), figsize=(3.2 * len(plot_samplers), 1.1 * D), sharex=True)
        axes = np.atleast_2d(axes)
        for j, s in enumerate(plot_samplers):
            a = z[f"act__{s}"]
            for d in range(D):
                ax = axes[d, j]
                for k in range(a.shape[0]):
                    ax.plot(a[k, :, d], color=colors[j % 10], alpha=0.35, lw=0.8)
                ax.plot(a[:, :, d].mean(0), color="k", lw=1.2)
                ax.plot(gt[:, d], "--", color="gray", lw=1.0)
                ax.set_ylim(min(gt[:, d].min(), a[..., d].min()) - 0.2, max(gt[:, d].max(), a[..., d].max()) + 0.2)
                ax.tick_params(labelsize=6)
                if d == 0:
                    ax.set_title(s, fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"j{d}", fontsize=7)
        fig.suptitle(f"{decoded[cid]['name']}: {seeds} seeds (thin), seed mean (black), ground truth (dashed)", fontsize=9)
        fig.tight_layout(); fig.savefig(media / "figures" / f"actions_{decoded[cid]['name']}.png", dpi=150); plt.close(fig)
        # PCA bundle: fit on all samplers' samples of this clip
        allsamp = np.concatenate([z[f"act__{s}"].reshape(seeds, -1) for s in plot_samplers], axis=0)
        mu = allsamp.mean(0)
        _, _, vt = np.linalg.svd(allsamp - mu, full_matrices=False)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        for j, s in enumerate(plot_samplers):
            p = (z[f"act__{s}"].reshape(seeds, -1) - mu) @ vt[:2].T
            ax.scatter(p[:, 0], p[:, 1], color=colors[j % 10], label=s, s=18, alpha=0.8)
        g = (gt.reshape(1, -1) - mu) @ vt[:2].T
        ax.scatter(g[:, 0], g[:, 1], marker="*", s=160, color="k", label="ground truth")
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2"); ax.legend(fontsize=6); ax.set_title(decoded[cid]["name"], fontsize=8)
        fig.tight_layout(); fig.savefig(media / "figures" / f"pca_{decoded[cid]['name']}.png", dpi=150); plt.close(fig)

    # Pixel-space metrics: frame metrics per sampler and task, FID / KID pooled over shards
    pix_rows, feats = [], {}
    for pm in Path(args.bank).glob("shard_*/pixel/frame_metrics.json"):
        for cid, d in json.loads(pm.read_text()).items():
            for s, m in d["metrics"].items():
                row = dict(clip_id=int(cid), task=d["task"], sampler=s)
                for k in ("psnr", "ssim", "lpips"):
                    row[f"mean_vs_gt_{k}"] = m["mean_vs_gt"].get(k, float("nan"))
                    row[f"seed_vs_gt_{k}"] = float(np.mean([x[k] for x in m["seed_vs_gt"]])) if m["seed_vs_gt"] else float("nan")
                    row[f"seed_vs_seed_{k}"] = float(np.mean([x[k] for x in m["seed_vs_seed"]])) if m["seed_vs_seed"] else float("nan")
                pix_rows.append(row)
        for f in pm.parent.glob("features_*.npz"):
            name = f.stem[len("features_"):]
            feats.setdefault(name, {}).update(np.load(f))
    if pix_rows:
        from flowmap_core import video_metrics as vm
        pfields = [f"{a}_{k}" for a in ("seed_vs_gt", "mean_vs_gt", "seed_vs_seed") for k in ("psnr", "ssim", "lpips")]
        pix_samplers = [s for s in samplers if any(r["sampler"] == s for r in pix_rows)]
        md.append("## Pixel space (decoded head camera, 8 predicted frames per clip)\n")
        md.append("Frame metrics per clip (means over frames, then over clips): seed vs truth, seed mean vs truth, "
                  "seed vs seed (the visual spread; 0 = seeds decode to the same frames).\n")
        po = aggregate(pix_rows, ["sampler"], pfields)
        md.append(md_table(["sampler", "n"] + pfields, [[s, str(po[(s,)]["n"])] + [fmt(po[(s,)][f]) for f in pfields]
                                                       for s in pix_samplers if (s,) in po]))
        # Distribution metrics against the truth's frames: FID over all pooled frames, KID blocked by clip.
        if "gt" in feats:
            gt_keys = sorted(feats["gt"])
            gt_all = np.concatenate([feats["gt"][k] for k in gt_keys])
            gt_groups = np.repeat(np.arange(len(gt_keys)), [len(feats["gt"][k]) for k in gt_keys])
            task_of = {f"c{r['clip_id']}": r["task"] for r in pix_rows}
            lines, per_task_kid = [], {}
            for name in sorted(n for n in feats if n != "gt"):
                d = feats[name]
                keys = [k for k in gt_keys if k in d]
                if len(keys) < 2:
                    continue
                gen = np.concatenate([d[k] for k in keys])
                ref = np.concatenate([feats["gt"][k] for k in keys])
                groups = np.repeat(np.arange(len(keys)), [len(d[k]) for k in keys])
                fid = vm.feature_distance(gen, ref)
                kid = 1000 * vm.kernel_distance_blocked(gen, ref, groups, groups)
                lines.append([name.replace("_", " | ", 1), str(len(gen)), f"{fid:.1f}", f"{kid:.2f}"])
                for task in tasks:
                    tk = [k for k in keys if task_of.get(k) == task]
                    if len(tk) >= 2:
                        g = np.concatenate([d[k] for k in tk]); rr = np.concatenate([feats["gt"][k] for k in tk])
                        gg = np.repeat(np.arange(len(tk)), [len(d[k]) for k in tk])
                        per_task_kid.setdefault(name, {})[task] = 1000 * vm.kernel_distance_blocked(g, rr, gg, gg)
            md.append("Inception-feature distances to the truth's frames, pooled over all clips (FID is biased at a "
                      "few thousand frames: compare rows, not absolute values; KID x1000 is unbiased, same-clip pairs "
                      "left out). `sampler | mean` = decoded seed mean, `sampler | seedk` = one seed.\n")
            md.append(md_table(["decoded set", "frames", "FID", "KID x1000"], lines))
            if per_task_kid:
                names = sorted(per_task_kid)
                md.append("KID x1000 per task:\n")
                md.append(md_table(["task"] + [n.replace("_", " | ", 1) for n in names],
                                   [[t] + [f"{per_task_kid[n][t]:.2f}" if t in per_task_kid[n] else "-" for n in names] for t in tasks]))
        # per task LPIPS spread figure + table
        pt = aggregate(pix_rows, ["task", "sampler"], ["seed_vs_seed_lpips", "mean_vs_gt_lpips", "seed_vs_gt_lpips"])
        md.append("LPIPS per task: seed vs seed (spread) | seed mean vs truth | seed vs truth.\n")
        md.append(md_table(["task"] + pix_samplers,
                           [[t] + [" | ".join(fmt(pt[(t, s)][f], 3) for f in ("seed_vs_seed_lpips", "mean_vs_gt_lpips", "seed_vs_gt_lpips"))
                                   if (t, s) in pt else "-" for s in pix_samplers] for t in tasks]))
        fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(tasks)), 4))
        width = 0.8 / max(len(pix_samplers), 1)
        for i, s in enumerate(pix_samplers):
            vals = [pt[(t, s)]["seed_vs_seed_lpips"][0] if (t, s) in pt else np.nan for t in tasks]
            errs = [pt[(t, s)]["seed_vs_seed_lpips"][1] if (t, s) in pt else np.nan for t in tasks]
            ax.bar(np.arange(len(tasks)) + i * width, vals, width, yerr=errs, label=s, color=colors[i % 10])
        ax.set_xticks(np.arange(len(tasks)) + 0.4); ax.set_xticklabels(tasks, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("LPIPS between seeds (decoded head camera)"); ax.legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(media / "figures" / "lpips_seed_spread_per_task.png", dpi=200); plt.close(fig)
        with open(media / "pixel_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pix_rows[0]))
            w.writeheader()
            w.writerows(pix_rows)

    # Copy the videos' index into the report
    if decoded:
        md.append("## Decoded clips (videos in `videos/`, action and PCA figures in `figures/`)\n")
        rows_v = []
        for cid, d in sorted(decoded.items(), key=lambda kv: (kv[1]["task"], -kv[1]["ref_spread"])):
            for s, pix in d["pixel"].items():
                rows_v.append([d["name"], s, f"{pix['psnr_mean_vs_gt']:.1f}", f"{np.mean(pix['psnr_seed_vs_gt']):.1f}",
                               f"{np.mean(pix['psnr_seed_vs_seed']):.1f}" if pix["psnr_seed_vs_seed"] else "-"])
        md.append(md_table(["clip", "sampler", "PSNR mean vs GT", "PSNR seed vs GT", "PSNR seed vs seed"], rows_v))
    (media / "README.md").write_text("\n".join(md))
    # videos: hard-link or copy into media/videos
    vdir = media / "videos"
    vdir.mkdir(exist_ok=True)
    import shutil
    for v in Path(args.bank).glob("shard_*/videos/*.mp4"):
        for ext in (".mp4", ".png"):
            src = v.with_suffix(ext)
            if src.exists() and not (vdir / src.name).exists():
                shutil.copy2(src, vdir / src.name)
    log(f"report written to {media}")


# ---------------------------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--bank", required=True)
    s.add_argument("--cache", default="data/latent_cache/robotwin_s8_v1")
    s.add_argument("--config-name", default="flowmap_robotwin_lmd_grid")
    s.add_argument("--tasks", required=True, help="comma-separated RoboTwin task names")
    s.add_argument("--clips-per-task", type=int, default=24)
    s.add_argument("--clip-seed", type=int, default=0)
    s.set_defaults(func=select)
    s = sub.add_parser("sample")
    s.add_argument("--bank", required=True)
    s.add_argument("--shard", default="0/1")
    s.add_argument("--spec", action="append", required=True, help="model=checkpoint")
    s.add_argument("--sampler", action="append", required=True, help="<model>-<map|euler>:K,K,...")
    s.add_argument("--seeds", type=int, default=8)
    s.add_argument("--clips-per-batch", type=int, default=2)
    s.add_argument("--decode-per-task", type=int, default=3)
    s.add_argument("--decode-seeds", type=int, default=4)
    s.add_argument("--decode-rank-sampler", default="fm-euler:32")
    s.add_argument("--decode-samplers", default="fm-euler:1,fm-euler:32,lmd-map:1,lmd-euler:1")
    s.add_argument("--pixel-samplers", default="fm-euler:1,fm-euler:32,lmd-map:1,lmd-euler:1",
                   help="samplers decoded for every clip (PSNR/SSIM/LPIPS, FID/KID features)")
    s.add_argument("--pixel-seeds", type=int, default=2, help="seeds decoded per clip and sampler; 0 skips pixel metrics")
    s.set_defaults(func=sample)
    s = sub.add_parser("report")
    s.add_argument("--bank", required=True)
    s.add_argument("--media", required=True)
    s.add_argument("--t50-dir", default=None, help="evaluate_results/robotwin dir with the 50-task summaries")
    s.add_argument("--plot-samplers", default="fm-euler:1,fm-euler:32,lmd-map:1,lmd-euler:1")
    s.set_defaults(func=report)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
