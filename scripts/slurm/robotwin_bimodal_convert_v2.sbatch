#!/bin/bash
#SBATCH --job-name=fm-bimodal-convert-v2
#SBATCH --account=gus26036
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=168G
#SBATCH --time=16:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# The 16 bimodal RoboTwin variants x 550 episodes (collected on the RTX cluster ivi-cn031, 2026-12-03/04, one code
# version and one GPU type per variant; faster-wams/notes/robotwin-bimodal-tasks.md §7.16) -> one LeRobot v2.1 dataset
# in the layout of data/robotwin2.0_3d/robotwin2.0_3d, with the same converter and flags as v1
# (robotwin_bimodal_convert.sbatch): AV1 RGB (libsvtav1 -crf 30 -g 2), FFV1 and x264rgb depth, intrinsics,
# per-episode instruction lists, fps 50 (frames 1:1 with the raw HDF5).
# Sources (the permanent raw archive in project space): data/robotwin_bimodal_raw (the nine second-batch variants +
# handover_mic_either_low) and data/robotwin_bimodal_raw_rtx_six (the first six, re-collected from scratch).
# Order: variants 1-16 (1-6 = v1's order, 7-15 = the nine in the notes' §7.10 table, 16 = handover_mic_either_low),
# each randomized s0..s19 then clean s0..s1, so every variant is one contiguous block with its clean scenes last.
# Then meta/episode_branches.jsonl (source task/shard/episode/seed, rendered branch cross-checked against the gate's
# drawn branch, p, u, scene, counterfactual steps per branch, code commit) and meta/bimodal_manifest.json. The
# sidecar also checks that each variant's env code was last changed before its first episode was written (one code
# version per variant).
# CPU only. The static FFmpeg 8.1 (tools/ffmpeg-8.1-static) provides libsvtav1, which the EESSI module lacks.
#   sbatch scripts/slurm/robotwin_bimodal_convert_v2.sbatch [OUT_DIR] [WORKERS]
# Smoke test on a subset: ONLY_TASKS="t1 t2" ONLY_CONFIGS="bimodal_clean_s0" bash <this> OUT 4
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
out="$(realpath -m "${1:-data/robotwin_bimodal_v2}")"
workers="${2:-48}"
RAW_NEW=$PWD/data/robotwin_bimodal_raw
RAW_SIX=$PWD/data/robotwin_bimodal_raw_rtx_six
SIX=(click_bell_either put_two_bottles_dustbin place_empty_cup_sides handover_block_or_direct move_can_pot_sides
     blocks_ranking_rgb_anyorder)
NINE=(place_burger_fries_anyorder place_cans_plasticbox_anyorder place_dual_shoes_anyorder place_a2b_either
      handover_mic_either stack_bowls_two_anyorder stack_bowls_three_anyorder blocks_ranking_size_anyorder
      stack_blocks_three_anyorder)
TASKS=("${SIX[@]}" "${NINE[@]}" handover_mic_either_low)
CONFIGS=($(printf 'bimodal_randomized_s%d ' $(seq 0 19)) bimodal_clean_s0 bimodal_clean_s1)
[[ -n ${ONLY_TASKS:-} ]] && read -r -a TASKS <<< "$ONLY_TASKS"
[[ -n ${ONLY_CONFIGS:-} ]] && read -r -a CONFIGS <<< "$ONLY_CONFIGS"
source ../env_flexpi_robotwin.sh   # h5py, cv2, pyarrow (fm_env has no h5py)
export PATH="$(realpath ../tools/ffmpeg-8.1-static/bin):$PATH" OMP_NUM_THREADS=2
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libsvtav1 || { echo "ffmpeg without libsvtav1" >&2; exit 2; }
[[ -e $out ]] && { echo "$out exists; move it away first (the converter's --overwrite deletes it)" >&2; exit 2; }
dirs=() names=()
for t in "${TASKS[@]}"; do
  root=$RAW_NEW; [[ " ${SIX[*]} " == *" $t "* ]] && root=$RAW_SIX
  for c in "${CONFIGS[@]}"; do
    d=$root/$t/$c
    n_h5=$(ls "$d"/data/*.hdf5 | wc -l); n_in=$(ls "$d"/instructions/*.json | wc -l)
    (( n_h5 == n_in )) || { echo "$t $c: $n_h5 HDF5 but $n_in instruction files" >&2; exit 2; }
    dirs+=("$d"); names+=("$t")
  done
done
echo "[convert] ${#dirs[@]} sources (${#TASKS[@]} tasks) -> $out workers=$workers node=$(hostname) rev=$(git rev-parse --short HEAD) start=$(date)"
( cd third_party/RoboTwin && time python script/convert_robotwin_to_lerobot.py --raw-dirs "${dirs[@]}" \
    --task-names "${names[@]}" --out-dir "$out" --fps 50 --depth-codec both --workers "$workers" ) 2>&1 \
  | tr '\r' '\n' | grep -v 'it/s\]\s*$'

python - "$out" "${SLURM_JOB_ID:-local}" "${TASKS[*]}" "${dirs[@]}" <<'EOF'
import glob, h5py, json, os, subprocess, sys, time
out, job, tasks, dirs = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4:]
VARIANT = {t: i + 1 for i, t in enumerate(tasks)}
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
ENV = "third_party/RoboTwin/envs"
# code per variant: the last commit touching its env file (handover_mic_either_low subclasses handover_mic_either)
code_files = {t: [f"{ENV}/{t}.py"] + ([f"{ENV}/handover_mic_either.py"] if t == "handover_mic_either_low" else [])
              for t in tasks}
shared = ["third_party/RoboTwin/envs/_bimodal.py", "third_party/RoboTwin/envs/_base_task.py",
          "third_party/RoboTwin/script/collect_data_bimodal.py"]
code = {}
for t in tasks:
    h, ts = git("log", "-1", "--format=%h %at", "--", *code_files[t], *shared).split()
    code[t] = {"commit": h, "time": int(ts)}
lengths = [json.loads(l)["length"] for l in open(os.path.join(out, "meta", "episodes.jsonl"))]
rows, new_idx, sources, first_write = [], 0, [], {}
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
    sources.append({"task": task, "shard": shard, "dir": d, "episodes": len(eps), "skipped": skip})
    for e in eps:
        h5 = os.path.join(d, "data", f"episode{e}.hdf5")
        first_write[task] = min(first_write.get(task, 1e18), os.path.getmtime(h5))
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
                     "steps_by_branch": g.get("steps_by_branch"), "length": n, "code": code[task]["commit"],
                     "render_gpu": "RTX 6000 Ada"})
        new_idx += 1
assert new_idx == len(lengths), (new_idx, len(lengths))
for t in tasks:   # one code version per variant: no change to its code after its first episode was written
    assert code[t]["time"] < first_write[t], (t, code[t], time.ctime(first_write[t]))
with open(os.path.join(out, "meta", "episode_branches.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "job": job, "git_head": git("rev-parse", "HEAD"),
           "git_dirty_paths": git("status", "--porcelain", "--", "third_party/RoboTwin").splitlines(),
           "converter": "third_party/RoboTwin/script/convert_robotwin_to_lerobot.py --fps 50 --depth-codec both",
           "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0],
           "collection": {"host": "ivi-cn031, 4 x RTX 6000 Ada (spp 32 + OIDN; head PSNR vs the A100 references 55.5 dB)",
                          "dates": "2026-12-03/04", "records": "faster-wams/bimodal_robotwin_port/returned/ivi-cn031",
                          "fixes": "flowmap-flex-pi commits ba4d037..3e617ad (the 34 patches from the RTX cluster)"},
           "variants": {t: {"variant": VARIANT[t], "code": code[t]["commit"],
                            "first_episode_written": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(first_write[t])),
                            "episodes": sum(r["task"] == t for r in rows)} for t in tasks},
           "episodes": new_idx, "frames": sum(lengths), "sources": sources,
           "norm_stats_for_training": "checkpoints/released/flexpi-robotwin/dataset_stats.json (base z-scoring)"},
          open(os.path.join(out, "meta", "bimodal_manifest.json"), "w"), indent=2)
print(f"[convert] sidecar: {new_idx} episodes, {sum(lengths)} frames; per variant:",
      {t: sum(r['task'] == t for r in rows) for t in tasks})
EOF
du -sh "$out"; ls "$out/meta"
echo "[convert] done at $(date)"
