#!/bin/bash
#SBATCH --job-name=fm-bimodal-convert
#SBATCH --account=gus26036
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# Raw bimodal RoboTwin episodes -> one LeRobot v2.1 dataset in the layout of data/robotwin2.0_3d/robotwin2.0_3d
# (faster-wams/notes/robotwin-bimodal-tasks.md §2.2), with script/convert_robotwin_to_lerobot.py: AV1 RGB
# (libsvtav1 -crf 30 -g 2), FFV1 and x264rgb depth, intrinsics, per-episode instruction lists, fps 50 as the base set
# (frames 1:1 with the raw HDF5; native rate 250/15 Hz). Source order: variants 1..6 of the notes' table, each as
# randomized s0..s7 then clean s0..s1, so every variant is one contiguous block with its clean scenes last. Episodes
# are the HDF5 files that exist (skip_episodes.json gaps are dropped and renumbered by the converter).
# Then meta/episode_branches.jsonl, one line per new episode: source (task, shard, episode, seed), the branch the
# rendered episode took (scene_info) and the gate's record (drawn branch, p, u, scene variables, counterfactual
# steps per branch), and the GPU type that rendered it; and meta/bimodal_manifest.json (sources, counts, code).
# CPU only. The static FFmpeg 8.1 (tools/ffmpeg-8.1-static) provides libsvtav1, which the EESSI module lacks.
#   ../tools/hold/hold_run.sh -g 0 -c 48 -m 200G scripts/slurm/robotwin_bimodal_convert.sbatch
#   sbatch scripts/slurm/robotwin_bimodal_convert.sbatch [OUT_DIR] [WORKERS]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
out="$(realpath -m "${1:-data/robotwin_bimodal_v1}")"
workers="${2:-24}"
RAW=/scratch-shared/sbhethanabhotl1/robotwin_bimodal/raw
TASKS=(click_bell_either put_two_bottles_dustbin place_empty_cup_sides handover_block_or_direct move_can_pot_sides
       blocks_ranking_rgb_anyorder)
CONFIGS=($(printf 'bimodal_randomized_s%d ' 0 1 2 3 4 5 6 7) bimodal_clean_s0 bimodal_clean_s1)
source ../env_flexpi_robotwin.sh   # h5py, cv2, pyarrow (fm_env has no h5py)
export PATH="$(realpath ../tools/ffmpeg-8.1-static/bin):$PATH" OMP_NUM_THREADS=2
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libsvtav1 || { echo "ffmpeg without libsvtav1" >&2; exit 2; }
[[ -e $out ]] && { echo "$out exists; move it away first (the converter's --overwrite deletes it)" >&2; exit 2; }
dirs=() names=()
for t in "${TASKS[@]}"; do for c in "${CONFIGS[@]}"; do
  d=$RAW/$t/$c
  n_h5=$(ls "$d"/data/*.hdf5 | wc -l); n_in=$(ls "$d"/instructions/*.json | wc -l)
  (( n_h5 == n_in )) || { echo "$t $c: $n_h5 HDF5 but $n_in instruction files" >&2; exit 2; }
  dirs+=("$d"); names+=("$t")
done; done
echo "[convert] ${#dirs[@]} sources -> $out workers=$workers node=$(hostname) start=$(date)"
( cd third_party/RoboTwin && time python script/convert_robotwin_to_lerobot.py --raw-dirs "${dirs[@]}" \
    --task-names "${names[@]}" --out-dir "$out" --fps 50 --depth-codec both --workers "$workers" ) 2>&1 \
  | tr '\r' '\n' | grep -v 'it/s\]\s*$'

python - "$out" "$RAW" "${SLURM_JOB_ID:-local}" "${dirs[@]}" <<'EOF'
import glob, h5py, json, os, subprocess, sys, time
out, raw, job, dirs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
VARIANT = {t: i + 1 for i, t in enumerate(["click_bell_either", "put_two_bottles_dustbin", "place_empty_cup_sides",
                                           "handover_block_or_direct", "move_can_pot_sides", "blocks_ranking_rgb_anyorder"])}
# episodes re-rendered on H100 by robotwin_bimodal_fix.sbatch (hold run 288929460025); all others on A100
FIX_START = time.mktime(time.strptime("2026-11-06 14:35:45", "%Y-%m-%d %H:%M:%S"))
lengths = [json.loads(l)["length"] for l in open(os.path.join(out, "meta", "episodes.jsonl"))]
rows, new_idx, sources = [], 0, []
for d in dirs:
    task, shard = d.rstrip("/").split("/")[-2:]
    seeds = [int(s) for s in open(os.path.join(d, "seed.txt")).read().split()]
    gate = {}
    for l in open(os.path.join(d, "gate.jsonl")):
        r = json.loads(l)
        if r.get("kept"):
            gate[r["seed"]] = r
    info = json.load(open(os.path.join(d, "scene_info.json")))
    skip = json.load(open(os.path.join(d, "skip_episodes.json"))) if os.path.exists(os.path.join(d, "skip_episodes.json")) else {}
    eps = sorted(int(os.path.basename(p)[7:-5]) for p in glob.glob(os.path.join(d, "data", "episode*.hdf5")))
    sources.append({"task": task, "shard": shard, "episodes": len(eps), "skipped": skip})
    for e in eps:
        h5 = os.path.join(d, "data", f"episode{e}.hdf5")
        with h5py.File(h5, "r") as f:
            n = f["joint_action/vector"].shape[0]
        assert n == lengths[new_idx], (task, shard, e, n, lengths[new_idx])
        g = gate[seeds[e]]
        si = info[f"episode_{e}"]
        branch = (si.get("bimodal") or {}).get("branch")
        assert branch == g["drawn"], (task, shard, e, branch, g["drawn"])
        rows.append({"episode_index": new_idx, "task": task, "variant": VARIANT[task], "shard": shard,
                     "setting": "clean" if "clean" in shard else "randomized", "src_episode": e, "seed": seeds[e],
                     "branch": branch, "p": g["p"], "u": g["u"], "scene": g.get("scene"),
                     "steps_by_branch": g.get("steps_by_branch"), "length": n,
                     "render_gpu": "H100" if os.path.getmtime(h5) >= FIX_START else "A100"})
        new_idx += 1
assert new_idx == len(lengths), (new_idx, len(lengths))
with open(os.path.join(out, "meta", "episode_branches.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "job": job, "raw_root": raw, "git_head": git("rev-parse", "HEAD"),
           "git_dirty_paths": git("status", "--porcelain", "--", "third_party/RoboTwin/script").splitlines(),
           "converter": "third_party/RoboTwin/script/convert_robotwin_to_lerobot.py --fps 50 --depth-codec both",
           "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0],
           "episodes": new_idx, "frames": sum(lengths), "sources": sources,
           "render_gpu_counts": {g: sum(r["render_gpu"] == g for r in rows) for g in ("A100", "H100")},
           "norm_stats_for_training": "checkpoints/released/flexpi-robotwin/dataset_stats.json (base z-scoring)"},
          open(os.path.join(out, "meta", "bimodal_manifest.json"), "w"), indent=2)
print(f"[convert] sidecar: {new_idx} episodes, {sum(lengths)} frames; per variant:",
      {v: sum(r['variant'] == v for r in rows) for v in range(1, 7)})
EOF
du -sh "$out"; ls "$out/meta"
echo "[convert] done at $(date)"
