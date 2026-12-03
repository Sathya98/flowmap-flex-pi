#!/bin/bash -l
#SBATCH --job-name=fm-bimodal-archive
#SBATCH --account=gus26036
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# Copy the bimodal collection's raw output off scratch-shared (purged 14 days after writing) into project space,
# so the RoboTwin-native HDF5 survives for a dataset release (user, 2026-12-03: "keep the raw files in project space";
# faster-wams/notes/robotwin-bimodal-tasks.md §7.13: the first collection's raw output was lost to the purge).
# Kept per unit <task>/<shard>/: data/episode*.hdf5 (all cameras' JPEG RGB + depth, intrinsics + extrinsics per
# frame, joint actions, end-effector poses), _traj_data/ (the planned trajectories phase 2 replays), video/ (RoboTwin's
# head-camera mp4), seed.txt, gate.jsonl, scene_info.json, skip_episodes.json, instructions/. Not kept: .cache/
# (per-frame pickles, deleted after each episode) and probe/benchmark units.
# Idempotent (rsync): run after every collection job (robotwin_bimodal_collect.sbatch submits it with afterany on
# itself). A unit still being written by another job is copied as it stands and completed by the next run; the run
# after the last collection job is the complete one. Ends with a per-unit check that every source file exists in
# the copy with the same size, and a manifest (counts, bytes) in $DST/_manifests/.
#   sbatch --dependency=afterany:<collect job> scripts/slurm/robotwin_bimodal_archive_raw.sbatch
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
SRC="${SRC:-/scratch-shared/sbhethanabhotl1/robotwin_bimodal/raw}"
DST="${DST:-data/robotwin_bimodal_raw}"
mkdir -p "$DST/_manifests"
echo "[archive] $SRC -> $DST start=$(date) node=$(hostname)"
EXCL=(--exclude='.cache/' --exclude='.claim*/' --exclude='bimodal_bench*/' --exclude='bimodal_probe*/')
rsync -a "${EXCL[@]}" "$SRC/" "$DST/"; rc=$?
echo "[archive] rsync exit $rc at $(date)"
python3 - "$SRC" "$DST" "${SLURM_JOB_ID:-local}" <<'EOF'
import json, os, sys, time
src, dst, job = sys.argv[1:4]
units, missing = [], []
for task in sorted(os.listdir(src)):
    for shard in sorted(os.listdir(os.path.join(src, task))):
        if shard.startswith(("bimodal_bench", "bimodal_probe")):
            continue
        s, d = os.path.join(src, task, shard), os.path.join(dst, task, shard)
        n_files = n_bytes = 0
        for root, dirs, files in os.walk(s):
            dirs[:] = [x for x in dirs if x != ".cache" and not x.startswith(".claim")]
            for f in files:
                p = os.path.join(root, f)
                q = os.path.join(d, os.path.relpath(p, s))
                size = os.path.getsize(p)
                if not os.path.exists(q) or os.path.getsize(q) != size:
                    missing.append(q)
                n_files += 1; n_bytes += size
        if n_files == 0:
            continue
        cnt = lambda sub, ext: len([f for f in os.listdir(os.path.join(d, sub)) if f.endswith(ext)]) if os.path.isdir(os.path.join(d, sub)) else 0
        units.append({"task": task, "shard": shard, "files": n_files, "bytes": n_bytes, "hdf5": cnt("data", ".hdf5"),
                      "traj": cnt("_traj_data", ".pkl"), "video": cnt("video", ".mp4"),
                      "instructions": cnt("instructions", ".json")})
out = os.path.join(dst, "_manifests", f"archive_{job}.json")
json.dump({"job": job, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "src": src, "units": units,
           "missing_or_size_mismatch": missing}, open(out, "w"), indent=1)
tot = sum(u["bytes"] for u in units)
print(f"[archive] {len(units)} units, {sum(u['hdf5'] for u in units)} hdf5, {tot / 1e9:.1f} GB; "
      f"missing or size mismatch: {len(missing)}; manifest {out}")
for q in missing[:20]:
    print("  MISSING", q)
sys.exit(1 if missing else 0)
EOF
rc2=$?
echo "[archive] done rc=$rc check=$rc2 at $(date)"
exit $(( rc || rc2 ))
