#!/bin/bash -l
#SBATCH --job-name=fm-bimodal-fix
#SBATCH --account=gus26036
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=3
#SBATCH --cpus-per-task=48
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# Finish the bimodal shards whose phase-2 replay hangs (faster-wams/notes/robotwin-bimodal-tasks.md §7.5), and record
# where it hangs. 28828791 and its resume 28866723 stopped at the same frame of the same seed in three shards
# (bottles randomized_s4 ep 24, handover randomized_s0 ep 6 and randomized_s7 ep 3), so the hang is deterministic,
# and the episodes after it in the shard were never rendered (phase 2 renders in order).
# One collector per unit, each on its own GPU. Per unit, up to MAX_SKIPS+1 attempts:
#   - run the normal resumable collector (seed.txt, saved trajectories, skips existing HDF5) with Python's fault
#     handler on and unbuffered output, so the log keeps what it printed;
#   - if no file under the unit dir changes for STALL_MIN minutes: native stacks of the collector and its children
#     (eu-stack, a system tool), then SIGABRT, on which the fault handler prints every thread's Python traceback,
#     then KILL;
#   - the first episode without HDF5 is the stuck one: add it to <unit>/skip_episodes.json (seed, cached frames,
#     log path) and run again; collect_data_bimodal.py never renders a skipped episode, and the instruction
#     generator numbers files by the scene_info key, so the gap does not shift the numbering.
# If an episode does not hang here (other GPU type: the earlier runs were on A100), it is rendered normally.
# At the end the ground truth goes to data/robotwin_bimodal_v1_meta/ as in robotwin_bimodal_collect.sbatch.
# Arguments (the environment does not reach a hold run): [--stall-min N] [--max-skips N] [task:config ...]
#   ../tools/hold/hold_run.sh scripts/slurm/robotwin_bimodal_fix.sbatch            # the three stuck units
#   sbatch scripts/slurm/robotwin_bimodal_fix.sbatch --stall-min 15 handover_block_or_direct:bimodal_randomized_s0
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
STALL_MIN=10 MAX_SKIPS=2 UNITS=()
while (( $# )); do
  case $1 in
    --stall-min) STALL_MIN=$2; shift 2 ;;
    --max-skips) MAX_SKIPS=$2; shift 2 ;;
    *:*) UNITS+=("$1"); shift ;;
    *) echo "bad argument: $1" >&2; exit 2 ;;
  esac
done
(( ${#UNITS[@]} )) || UNITS=(put_two_bottles_dustbin:bimodal_randomized_s4 handover_block_or_direct:bimodal_randomized_s0
                            handover_block_or_direct:bimodal_randomized_s7)
source ../env_flexpi_robotwin.sh
export OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore::UserWarning PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
ulimit -c 0   # SIGABRT must not write core files
NGPU=$(nvidia-smi -L | wc -l)
OUT="runs/diagnostics/bimodal_fix_${SLURM_JOB_ID:-local}"
META="data/robotwin_bimodal_v1_meta"
RT=third_party/RoboTwin
mkdir -p "$OUT" slurm_logs
git rev-parse HEAD > "$OUT/git_commit.txt"
cp $RT/script/collect_data_bimodal.py $RT/description/utils/generate_episode_instructions.py "$OUT/"   # uncommitted: keep the code that ran
cp "$0" "$OUT/" 2>/dev/null || true
[[ -L $RT/data ]] || ln -s /scratch-shared/sbhethanabhotl1/robotwin_bimodal/raw "$RT/data"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "[fix] units=[${UNITS[*]}] gpus=$NGPU stall_min=$STALL_MIN max_skips=$MAX_SKIPS out=$OUT node=$(hostname) start=$(date)"

first_missing() {   # $1 = unit dir: first episode index < episode_num with no HDF5 and not skipped, or nothing
  python - "$1" "$2" <<'EOF'
import json, os, sys
d, cfg = sys.argv[1], sys.argv[2]
n = next(int(l.split()[1]) for l in open(f"third_party/RoboTwin/task_config/{cfg}.yml") if l.startswith("episode_num:"))
n = min(n, len(open(os.path.join(d, "seed.txt")).read().split()))
skip = set(json.load(open(os.path.join(d, "skip_episodes.json")))) if os.path.exists(os.path.join(d, "skip_episodes.json")) else set()
print(next((i for i in range(n) if str(i) not in skip and not os.path.exists(os.path.join(d, "data", f"episode{i}.hdf5"))), ""))
EOF
}
add_skip() {        # $1 = unit dir, $2 = episode, $3 = log
  python - "$1" "$2" "$3" "${SLURM_JOB_ID:-local}" "$STALL_MIN" <<'EOF'
import json, os, sys, time
d, ep, log, job, stall = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
p = os.path.join(d, "skip_episodes.json")
db = json.load(open(p)) if os.path.exists(p) else {}
seeds = open(os.path.join(d, "seed.txt")).read().split()
cache = os.path.join(d, ".cache", f"episode{ep}")
db[str(ep)] = {"seed": int(seeds[ep]), "frames_cached": len(os.listdir(cache)) if os.path.isdir(cache) else 0,
               "reason": f"replay hung (no file change for {stall} min) here and at the same frame in 28828791 and "
                         f"28866723 (A100)", "job": job, "log": log, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(db, open(p, "w"), indent=2)
print(f"skip episode {ep} (seed {seeds[ep]}, {db[str(ep)]['frames_cached']} frames cached)")
EOF
}
worker() {          # $1 = GPU, $2 = task:config
  local gpu=$1 t=${2%%:*} c=${2#*:} d log t0 pid rc stalled ep attempt kids
  d=$RT/data/$t/$c; log=$OUT/${t}_${c}.log
  for (( attempt = 0; attempt <= MAX_SKIPS; attempt++ )); do
    t0=$(date +%s)
    echo "=== attempt $attempt on gpu $gpu at $(date)" >> "$log"
    ( cd $RT && CUDA_VISIBLE_DEVICES=$gpu exec python script/collect_data_bimodal.py "$t" "$c" >> "../../$log" 2>&1 ) &
    pid=$!; stalled=0
    while kill -0 $pid 2>/dev/null; do
      sleep 30
      if (( $(date +%s) - t0 > STALL_MIN * 60 )) && kill -0 $pid 2>/dev/null \
         && [[ -z $(find "$d" -newermt "$(date -d "-$STALL_MIN min" '+%F %T')" -print -quit 2>/dev/null) ]]; then
        ep=$(first_missing "$d" "$c")
        echo "[fix] gpu $gpu: $t $c STALLED on episode $ep (no file change in $STALL_MIN min) at $(date); dumping stacks"
        kids=$(pgrep -P $pid | tr '\n' ' ')
        { echo "=== STALL episode $ep at $(date); ps:"; ps -o pid,ppid,pcpu,rss,etime,stat,wchan:30,cmd --pid "$(echo $pid $kids | tr -s ' ' ,)" ;
          for p in $pid $kids; do echo "=== eu-stack -p $p"; timeout 120 eu-stack -p "$p" 2>&1 | head -400; done
          echo "=== SIGABRT (fault handler Python tracebacks follow)"; } >> "$log" 2>&1
        for p in $kids; do kill -ABRT "$p" 2>/dev/null; done; sleep 5
        kill -ABRT $pid 2>/dev/null; sleep 20
        kill -KILL $pid $kids 2>/dev/null; stalled=1
      fi
    done
    wait $pid; rc=$?
    echo "[fix] gpu $gpu: $t $c attempt $attempt exit $rc in $(( $(date +%s) - t0 )) s at $(date)"
    (( stalled )) || break
    [[ -n $ep ]] || { echo "[fix] gpu $gpu: $t $c stalled with no missing episode, giving up"; break; }
    echo "[fix] gpu $gpu: $t $c $(add_skip "$d" "$ep" "$log")"
  done
  (( stalled )) && echo "[fix] gpu $gpu: $t $c still stalling after $MAX_SKIPS skips, left incomplete"
}
i=0
for u in "${UNITS[@]}"; do worker $(( i % NGPU )) "$u" & i=$(( i + 1 )); done
wait
echo "[fix] all collectors finished at $(date)"

for u in "${UNITS[@]}"; do
  t=${u%%:*} c=${u#*:}; src=$RT/data/$t/$c; dst=$META/$t/$c; mkdir -p "$dst"
  for f in seed.txt gate.jsonl scene_info.json skip_episodes.json; do [[ -f $src/$f ]] && cp "$src/$f" "$dst/"; done
  [[ -d $src/instructions ]] && rsync -a --delete "$src/instructions/" "$dst/instructions/"
  echo "[fix] $t $c: seeds=$(wc -w < $src/seed.txt) hdf5=$(ls $src/data/*.hdf5 2>/dev/null | wc -l)" \
       "videos=$(ls $src/video/*.mp4 2>/dev/null | wc -l) instructions=$(ls $src/instructions/*.json 2>/dev/null | wc -l)" \
       "skipped=$(python -c "import json,sys; print(sorted(map(int, json.load(open(sys.argv[1])))))" $src/skip_episodes.json 2>/dev/null || echo '[]')"
done | tee "$OUT/counts.txt"
echo "[fix] done at $(date): $OUT"
