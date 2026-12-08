#!/usr/bin/env python
"""How much of a RoboTwin demonstration is fixed by what the policy sees in its first frame?

RoboTwin 2.0 demos come from a scripted expert (`play_once` of each task) and a seeded cuRobo planner: every branch
(which arm, which object first, which grasp) is a deterministic function of the scene, and no scene appears twice.
So the data cannot hold two trajectories for one observation. This script measures the next best thing on the
latent cache. For each episode it finds the same-task episode whose first frame looks most alike (nearest
neighbour in the cached first-frame latents) and asks how different the two trajectories are, against random
same-task pairs:

    ratio = median distance(look-alike pair) / median distance(random pair)

  ratio -> 0 : the trajectory is a smooth function of the visible scene (nothing for a sampler to branch on)
  ratio -> 1 : look-alike starts lead to trajectories as different as random ones (the data branches on something
               the first frame does not show, or the first frame is dominated by nuisance variation)

Per task it also labels each episode's discrete "program" (first arm to move, first gripper to close) and reports
how often look-alike starts disagree on it: those pairs are where a mean policy averages two programs.

Three first-frame features: the pointmap latent (depth composite: blind to lighting and texture randomisation),
the RGB video latent, and the DINO patch features of the composite (`dino`; semantic, the most object-sensitive).
The `feat` column of the report says how alike the look-alikes are (their feature distance over a random pair's);
first-arm disagreement on 50/50-arm tasks is the sharper check: a true look-alike shares the object's side.

Each 550-episode task block ends with 50 un-randomised episodes (500:550; verified 2026-11-01 by the tight
first-frame spread): `--episode-slice 500:550` runs the test on those, where only the objects move between scenes.

    python scripts/robotwin_data_multimodality.py --out runs/diagnostics/data_multimodality_<jobid> \
        [--tasks a,b] [--kinds pointmap_latents,video_latents,dino] [--episode-slice 500:550]
"""
import argparse
import csv
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "data/latent_cache/robotwin_s8_v1"
DATASET = REPO / "data/robotwin2.0_3d/robotwin2.0_3d"
SPREAD_TASKS = ("handover_block", "put_bottles_dustbin", "stack_blocks_three", "put_object_cabinet", "place_fan",
                "beat_block_hammer", "place_cans_plasticbox", "hanging_mug", "place_bread_basket", "open_microwave",
                "grab_roller", "click_bell", "stack_blocks_two", "press_stapler")
LEFT_ARM, RIGHT_ARM = slice(0, 6), slice(7, 13)
LEFT_GRIP, RIGHT_GRIP = 6, 13


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Pure functions (importable by the tests)
# ---------------------------------------------------------------------------------------------
def bf16_bits_to_float(x):
    return (np.asarray(x, np.int16).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def pca_reduce(x, k, seed=0):
    """Centre, then project onto the top-k right singular vectors (k <= min(n, d))."""
    x = np.asarray(x, np.float64)
    x = x - x.mean(0, keepdims=True)
    k = min(k, *x.shape)
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((x.shape[1], k + 8))
    y = x @ q
    for _ in range(3):                       # randomized subspace iteration: 3 passes are plenty for a ranking
        q, _ = np.linalg.qr(x.T @ y)
        y = x @ q
    u, s, vt = np.linalg.svd(y, full_matrices=False)
    return (x @ (q @ vt.T))[:, :k]


def nearest_neighbours(features):
    """Index and distance of each row's nearest other row (Euclidean)."""
    f = np.asarray(features, np.float64)
    sq = (f * f).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * f @ f.T
    np.fill_diagonal(d2, np.inf)
    nn = d2.argmin(1)
    return nn, np.sqrt(np.maximum(d2[np.arange(len(f)), nn], 0))


def resample(traj, n):
    """Linear resampling of a [T, D] trajectory to n points in normalised time."""
    traj = np.asarray(traj, np.float64)
    if len(traj) == 1:
        return np.repeat(traj, n, axis=0)
    src = np.linspace(0, 1, len(traj))
    dst = np.linspace(0, 1, n)
    return np.stack([np.interp(dst, src, traj[:, d]) for d in range(traj.shape[1])], 1)


def rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))


def program_labels(proprio, actions, move_thresh=0.3, grip_thresh=1.0):
    """Discrete labels of one episode from its stride-8 joint-state and action sequences ([T, 14], z-scored).
    first_arm: which arm's joints first leave the initial pose by > move_thresh (z units): 'left', 'right', 'both'
    (same step) or 'none'. first_grip: whose gripper action first drops > grip_thresh below its initial value."""
    p = np.asarray(proprio, np.float64)
    dev = np.abs(p - p[:1])
    left = np.flatnonzero(dev[:, LEFT_ARM].max(1) > move_thresh)
    right = np.flatnonzero(dev[:, RIGHT_ARM].max(1) > move_thresh)
    tl = left[0] if len(left) else np.inf
    tr = right[0] if len(right) else np.inf
    first_arm = "none" if tl == tr == np.inf else "both" if tl == tr else "left" if tl < tr else "right"
    a = np.asarray(actions, np.float64)
    gl = np.flatnonzero(a[0, LEFT_GRIP] - a[:, LEFT_GRIP] > grip_thresh)
    gr = np.flatnonzero(a[0, RIGHT_GRIP] - a[:, RIGHT_GRIP] > grip_thresh)
    cl = gl[0] if len(gl) else np.inf
    cr = gr[0] if len(gr) else np.inf
    first_grip = "none" if cl == cr == np.inf else "both" if cl == cr else "left" if cl < cr else "right"
    return dict(first_arm=first_arm, first_grip=first_grip)


def pair_stats(pairs, chunks, trajs, labels):
    """Median chunk / trajectory distance and label disagreement rates over a list of (i, j) pairs."""
    pairs = np.asarray(pairs)
    d_chunk = np.array([rms(chunks[i], chunks[j]) for i, j in pairs])
    d_traj = np.array([rms(trajs[i], trajs[j]) for i, j in pairs])
    out = dict(chunk=float(np.median(d_chunk)), traj=float(np.median(d_traj)), n=int(len(pairs)))
    for key in ("first_arm", "first_grip"):
        out[key + "_disagree"] = float(np.mean([labels[i][key] != labels[j][key] for i, j in pairs]))
    return out


def task_report(features_by_kind, chunks, trajs, labels, n_random=2000, seed=0):
    """All numbers of one task. features_by_kind: {name: [n, d] array}."""
    n = len(chunks)
    rng = np.random.default_rng(seed)
    rand = rng.integers(0, n, (n_random, 2))
    rand = rand[rand[:, 0] != rand[:, 1]]
    random_stats = pair_stats(rand, chunks, trajs, labels)
    rep = dict(n=n, random=random_stats, nn={})
    for kind, f in features_by_kind.items():
        nn, d = nearest_neighbours(f)
        s = pair_stats(np.stack([np.arange(n), nn], 1), chunks, trajs, labels)
        s["feature_dist"] = float(np.median(d))
        fr = f[rand[:, 0]] - f[rand[:, 1]]
        s["feature_dist_random"] = float(np.median(np.sqrt((fr * fr).sum(1))))
        s["chunk_ratio"] = s["chunk"] / max(random_stats["chunk"], 1e-12)
        s["traj_ratio"] = s["traj"] / max(random_stats["traj"], 1e-12)
        rep["nn"][kind] = s
    for key in ("first_arm", "first_grip"):
        vals = [l[key] for l in labels]
        rep[key + "_counts"] = {v: vals.count(v) for v in sorted(set(vals))}
    return rep


# ---------------------------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------------------------
def episode_table(dataset_dir, windows):
    eps = [json.loads(l) for l in open(Path(dataset_dir) / "meta/episodes.jsonl")]
    lengths = np.array([e["length"] for e in eps])
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    ep_of = np.searchsorted(starts, windows, side="right") - 1
    frame = windows - starts[ep_of]
    tmap = json.load(open(Path(dataset_dir) / "task_episode_map.json"))["tasks"]
    task_of_ep = np.empty(len(eps), dtype=object)
    for name, r in tmap.items():
        task_of_ep[r["episode_start"]:r["episode_end"] + 1] = name
    return dict(lengths=lengths, starts=starts, ep_of=ep_of, frame=frame, task_of_ep=task_of_ep, tasks=sorted(tmap),
                windows=np.asarray(windows))


def first_frame_features(cache, table, w0, kind):
    """[n, d] float32 features of the windows' first frame: a cached latent's first latent frame, or the DINO row."""
    if kind == "dino":
        rows = np.asarray(cache["dino_row_index"][w0][:, 0])
        assert np.array_equal(np.asarray(cache["dino_rows"][rows]), table["windows"][w0]), "DINO row 0 is not frame 0"
        lat = np.asarray(cache["dino_frames"][rows])            # [n, 768, patches]
    else:
        lat = np.asarray(cache[kind][w0][:, :, 0])              # first latent frame of the composite: [n, 48, 24, 20]
    return bf16_bits_to_float(lat).reshape(len(w0), -1)


def load_task(cache, table, task, kinds, episode_slice=None):
    """Per episode of the task: first-frame features (per kind), first chunk, stride-8 trajectory, labels.
    ``episode_slice``: a slice into the task's episode block (episodes 500:550 are the un-randomised ones)."""
    eps = np.flatnonzero(table["task_of_ep"] == task)
    if episode_slice is not None:
        eps = eps[episode_slice]
    w_all = np.flatnonzero(np.isin(table["ep_of"], eps))
    order = np.lexsort((table["frame"][w_all], table["ep_of"][w_all]))
    w_all = w_all[order]
    ep_w, frame_w = table["ep_of"][w_all], table["frame"][w_all]
    act = np.asarray(cache["action"][w_all])          # [W, 32, 14]
    pro = np.asarray(cache["proprio"][w_all])         # [W, 32, 14]
    w0 = w_all[frame_w == 0]
    assert len(w0) == len(eps), (task, len(w0), len(eps))
    feats = {kind: first_frame_features(cache, table, w0, kind) for kind in kinds}
    chunks, trajs, labels = [], [], []
    for e in eps:
        m = ep_w == e
        a_seq = act[m][:, 0]                          # action at frames 0, 8, 16, ... of the episode
        p_seq = pro[m][:, 0]
        chunks.append(act[m][0])                      # the first 32-step chunk
        trajs.append(resample(a_seq, 64))
        labels.append(program_labels(p_seq, a_seq))
    return feats, chunks, trajs, labels, eps


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------
def write_report(out, results, kinds, meta):
    rows = []
    for task, r in results.items():
        row = dict(task=task, spread_set=task in SPREAD_TASKS, n=r["n"], random_chunk=r["random"]["chunk"],
                   random_traj=r["random"]["traj"], random_arm_disagree=r["random"]["first_arm_disagree"],
                   random_grip_disagree=r["random"]["first_grip_disagree"],
                   first_arm_counts=json.dumps(r["first_arm_counts"]), first_grip_counts=json.dumps(r["first_grip_counts"]))
        for kind in kinds:
            s = r["nn"][kind]
            row.update({f"{kind}_chunk_ratio": s["chunk_ratio"], f"{kind}_traj_ratio": s["traj_ratio"],
                        f"{kind}_arm_disagree": s["first_arm_disagree"], f"{kind}_grip_disagree": s["first_grip_disagree"],
                        f"{kind}_feature_nn_over_random": s["feature_dist"] / max(s["feature_dist_random"], 1e-12)})
        rows.append(row)
    with open(out / "data_multimodality.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    main = kinds[0]
    rows.sort(key=lambda r: r[f"{main}_traj_ratio"])
    subset = (f"episodes {meta['episode_slice']} of each task block (500:550 = the un-randomised scenes)"
              if meta.get("episode_slice") else "all 550 episodes per task (500 randomised + 50 clean)")
    lines = ["# RoboTwin 2.0 demonstrations: how much does the first frame fix the trajectory?", "",
             f"Generated {meta['created']} by `scripts/robotwin_data_multimodality.py` (git {meta['git'][:8]}); cache "
             f"`{meta['cache']}`; {len(results)} tasks, {sum(r['n'] for r in results.values())} episodes: {subset}.", "",
             "For each episode, the same-task episode whose first frame is nearest in the cached latent (depth composite "
             "`pointmap`, or RGB `video`) is its look-alike. Distances are RMS over z-scored joint targets: `chunk` = the "
             "first 32-step chunk, `traj` = the whole episode resampled to 64 points. A ratio is the look-alike pairs' median "
             "over the random same-task pairs' median. `arm`/`grip` = share of pairs whose first-moving arm / first-closing "
             "gripper differ. `feat` = look-alike feature distance over random feature distance (how alike the look-alikes are).",
             ""]
    lines.append("| task | n | " + " | ".join(f"{k} feat | {k} chunk ratio | {k} traj ratio | {k} arm | {k} grip" for k in kinds)
                 + " | random arm | random grip | first arm counts |")
    lines.append("|---|---|" + "---|" * (5 * len(kinds)) + "---|---|---|")
    for r in rows:
        name = f"**{r['task']}**" if r["spread_set"] else r["task"]
        cells = []
        for k in kinds:
            cells += [f"{r[f'{k}_feature_nn_over_random']:.2f}", f"{r[f'{k}_chunk_ratio']:.2f}", f"{r[f'{k}_traj_ratio']:.2f}",
                      f"{r[f'{k}_arm_disagree']:.2f}", f"{r[f'{k}_grip_disagree']:.2f}"]
        lines.append(f"| {name} | {r['n']} | " + " | ".join(cells)
                     + f" | {r['random_arm_disagree']:.2f} | {r['random_grip_disagree']:.2f} | {r['first_arm_counts']} |")
    lines += ["", "Bold: the 14 tasks of the sample-spread study (`notes/flowmap-sample-spread-tests.md`).", ""]
    for k in kinds:
        tr = np.array([r[f"{k}_traj_ratio"] for r in rows])
        cr = np.array([r[f"{k}_chunk_ratio"] for r in rows])
        ad = np.array([r[f"{k}_arm_disagree"] for r in rows])
        rd = np.array([r["random_arm_disagree"] for r in rows])
        lines.append(f"- `{k}`: traj ratio median {np.median(tr):.2f} (min {tr.min():.2f}, max {tr.max():.2f}); chunk ratio "
                     f"median {np.median(cr):.2f}; first-arm disagreement look-alike {np.mean(ad):.2f} vs random {np.mean(rd):.2f}.")
    (out / "README.md").write_text("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 0.26 * len(rows) + 1.2))
        y = np.arange(len(rows))
        vals = [r[f"{main}_traj_ratio"] for r in rows]
        ax.barh(y, vals, color="#4C72B0", height=0.7)
        ax.axvline(1.0, color="#999999", lw=1, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels([r["task"] + (" *" if r["spread_set"] else "") for r in rows], fontsize=7)
        ax.set_xlabel(f"whole-trajectory distance, look-alike pair / random pair  ({main} first frame)")
        ax.set_title("RoboTwin 2.0: how much of the demonstration does the first frame fix?  (* = spread-study task)", fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, max(1.05, max(vals) * 1.05))
        fig.tight_layout()
        fig.savefig(out / "traj_ratio.png", dpi=150)
        plt.close(fig)
    except Exception as e:                           # the numbers are in the CSV; the figure is a convenience
        log(f"figure skipped: {e!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default=str(CACHE))
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--tasks", default=None, help="comma list; default all 50")
    p.add_argument("--kinds", default="pointmap_latents,video_latents,dino")
    p.add_argument("--episode-slice", default=None, help="a:b into each task's 550-episode block, e.g. 500:550 (clean)")
    p.add_argument("--pca", type=int, default=64)
    p.add_argument("--n-random", type=int, default=2000)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kinds = a.kinds.split(",")
    arrays = ["action", "proprio"] + [k for k in kinds if k != "dino"]
    if "dino" in kinds:
        arrays += ["dino_row_index", "dino_rows", "dino_frames"]
    cache = {k: np.load(Path(a.cache) / f"{k}.npy", mmap_mode="r") for k in arrays}
    windows = np.asarray(np.load(Path(a.cache) / "windows.npy"))
    table = episode_table(a.dataset, windows)
    tasks = a.tasks.split(",") if a.tasks else table["tasks"]
    episode_slice = slice(*[int(v) for v in a.episode_slice.split(":")]) if a.episode_slice else None
    log(f"{len(tasks)} tasks; features {kinds} (PCA {a.pca}); episodes {a.episode_slice or 'all'}; {len(windows)} windows")
    results = {}
    for task in tasks:
        t0 = time.perf_counter()
        feats, chunks, trajs, labels, eps = load_task(cache, table, task, kinds, episode_slice)
        reduced = {k: pca_reduce(v, a.pca) for k, v in feats.items()}
        results[task] = task_report(reduced, chunks, trajs, labels, n_random=a.n_random)
        r = results[task]
        log(f"{task}: n {r['n']}  " + "  ".join(
            f"{k}: traj ratio {r['nn'][k]['traj_ratio']:.2f} chunk ratio {r['nn'][k]['chunk_ratio']:.2f} "
            f"arm-disagree {r['nn'][k]['first_arm_disagree']:.2f}" for k in kinds)
            + f"  random arm-disagree {r['random']['first_arm_disagree']:.2f}  arms {r['first_arm_counts']}  ({time.perf_counter() - t0:.0f}s)")
        (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    meta = dict(created=datetime.datetime.now().isoformat(), cache=a.cache, kinds=kinds, pca=a.pca,
                episode_slice=a.episode_slice,
                git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    write_report(out, results, kinds, meta)
    log(f"wrote {out / 'README.md'}")


if __name__ == "__main__":
    main()
