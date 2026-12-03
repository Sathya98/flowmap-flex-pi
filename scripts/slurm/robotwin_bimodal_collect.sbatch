#!/bin/bash -l
#SBATCH --job-name=fm-bimodal-collect
#SBATCH --account=gus26036
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# Data collection of the bimodal RoboTwin variants (faster-wams/notes/robotwin-bimodal-tasks.md §2.1, C1+C2; 550
# episodes per variant since 2026-12-03, §7.11). Work unit = (task, shard config), 25 episodes each, disjoint seed
# ranges (task_config/bimodal_*_s*.yml, seed_start, all below the eval harness's 100000 * (1 + seed)):
#   bimodal_randomized_s0..s7    first collection (200 randomized per variant), seed_start 0, 10000, ..., 70000
#   bimodal_clean_s0..s1         the 50 clean episodes, seed_start 80000, 90000
#   bimodal_randomized_s8..s19   added for 500 randomized per variant, seed_start 2500, 7500, ..., 57500
# One gated collector (script/collect_data_bimodal.py) per unit; NGPU * PARALLEL_PER_GPU worker slots, each bound to
# one GPU, pull units from a shared queue, longest task first. Rendering is GPU ray-tracing bound: ~0.85 A100-s
# per saved frame all-in over the first collection (§7.11), so throughput scales with GPUs, not collectors.
# Resumable: a collector continues from its seed.txt and skips existing HDF5 episodes; resubmit after a timeout
# (units already complete are skipped without starting a collector; logs are appended).
# Output under third_party/RoboTwin/data -> /scratch-shared/sbhethanabhotl1/robotwin_bimodal/raw/<task>/<shard>/
# (14-day purge; robotwin_bimodal_archive_raw.sbatch, queued at job start with afterany, copies it to
# data/robotwin_bimodal_raw/ in project space); at the end the ground truth (seed.txt, gate.jsonl, scene_info.json,
# skip_episodes.json, instructions/) is copied to $META/<task>/<shard>/ in project space and the gate report to
# runs/diagnostics/bimodal_collect_<jobid>/.
#   sbatch scripts/slurm/robotwin_bimodal_collect.sbatch                       # the six, first-collection shards
#   sbatch --export=ALL,CONFIGS="$(printf 'bimodal_randomized_s%d ' $(seq 8 13))" ...   # top-up shards
#   sbatch --export=ALL,TASKS="stack_bowls_three_anyorder ...",CONFIGS="..." ...
#   sbatch -p gpu_h100 --cpus-per-task=64 --export=ALL,TASKS=...,CONFIGS=... ...   # same units: jobs share the work
# GPU: A100 or H100 (A100 user 2026-11-01; H100 too since 2026-12-03, user: "switching to a few h100s"). One render
# (3 cameras RGB-D, spp 32, one simulator) takes 282 ms on an A100 and 189 ms on an H100
# (runs/diagnostics/eval_speed/2754840{3,4}), ~1.5x, about the SBU price ratio. Collectors per GPU default to 3 on a
# 40 GB A100 and 4 on an 80+ GB H100 (PARALLEL_PER_GPU overrides). On gpu_h100 pass --cpus-per-task=64 (64 cores per
# node). spp 32 kept (user, 2026-11-02, again 2026-12-03).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
source ../env_flexpi_robotwin.sh
# unbuffered output + fault handler: a killed collector's log keeps what it printed and its Python tracebacks
export OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore::UserWarning PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
ulimit -c 0   # SIGABRT must not write core files
export BIMODAL_MAX_TRIES="${BIMODAL_MAX_TRIES:-100}"  # per 25-episode shard; a variant at G0 >= 0.9 needs ~28. Guards a collapse
STALL_MIN="${STALL_MIN:-20}"  # minutes without any file change under a unit dir before its collector counts as hung
MAX_SKIPS="${MAX_SKIPS:-3}"   # hung episodes skipped per unit (skip_episodes.json) before the unit is left incomplete
# longest first (frames per episode x branches in the gate), so the long units are not the stragglers
TASKS="${TASKS:-put_two_bottles_dustbin blocks_ranking_rgb_anyorder handover_block_or_direct place_empty_cup_sides move_can_pot_sides click_bell_either}"
CONFIGS="${CONFIGS:-$(printf 'bimodal_randomized_s%d ' 0 1 2 3 4 5 6 7) bimodal_clean_s0 bimodal_clean_s1}"
META="${META:-data/robotwin_bimodal_v1_meta}"
NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
# collectors per GPU: 3 on a 40 GB A100 (4-6 GB each, ~8 GB while cuRobo builds), 4 on an 80+ GB H100 (an H100 node
# has 64 cores for 4 GPUs: 4 cores per collector)
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
PARALLEL_PER_GPU="${PARALLEL_PER_GPU:-$(( ${GPU_MIB:-0} >= 60000 ? 4 : 3 ))}"
COLLECTOR="${COLLECTOR:-python script/collect_data_bimodal.py}"   # run from the RoboTwin dir; override only for tests
SLOTS=$(( NGPU * PARALLEL_PER_GPU ))
OUT="runs/diagnostics/bimodal_collect_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT" slurm_logs
RT=third_party/RoboTwin
git rev-parse HEAD > "$OUT/git_commit.txt"
git status --short -- $RT/envs $RT/script $RT/task_config $RT/description > "$OUT/git_status.txt"   # empty = clean tree
cp "$0" "$OUT/" 2>/dev/null || true
[[ -L $RT/data ]] || ln -s /scratch-shared/sbhethanabhotl1/robotwin_bimodal/raw "$RT/data"
# Raw output to project space after this job, however it ends (user, 2026-12-03: keep the raw files; submitted at the
# start so a timeout cannot skip it). ARCHIVE=0 for tests.
if [[ ${ARCHIVE:-1} != 0 && -n ${SLURM_JOB_ID:-} ]]; then
  echo "[collect] archive job $(sbatch --parsable --dependency=afterany:$SLURM_JOB_ID scripts/slurm/robotwin_bimodal_archive_raw.sbatch 2>&1 | tail -1) (afterany:$SLURM_JOB_ID)"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null
QUEUE="$OUT/queue.txt"
: > "$QUEUE"
for t in $TASKS; do
  [[ -f $RT/envs/$t.py ]] || { echo "missing envs/$t.py" >&2; exit 2; }
  for c in $CONFIGS; do
    [[ -f $RT/task_config/$c.yml ]] || { echo "missing task_config/$c.yml" >&2; exit 2; }
    echo "$t $c" >> "$QUEUE"
  done
done
echo "[collect] $(wc -l < "$QUEUE") units, tasks=[$TASKS] configs=[$CONFIGS] gpus=$NGPU slots=$SLOTS max_tries=$BIMODAL_MAX_TRIES stall_min=$STALL_MIN max_skips=$MAX_SKIPS meta=$META out=$OUT rev=$(git rev-parse --short HEAD) node=$(hostname) start=$(date)"

next_unit() {   # pop the first line of the queue under a lock
  flock "$QUEUE.lock" bash -c 'line=$(head -n 1 "$1"); [[ -n $line ]] && sed -i 1d "$1"; echo "$line"' _ "$QUEUE"
}
unit_done() {   # $1 = task, $2 = config: all episodes rendered and all instruction files written
  local d=$RT/data/$1/$2 n
  n=$(awk '/^episode_num:/{print $2}' "$RT/task_config/$2.yml")
  # episodes in skip_episodes.json are never rendered
  [[ -n $n && -f $d/skip_episodes.json ]] && n=$(( n - $(grep -c '"seed"' "$d/skip_episodes.json") ))
  [[ -n $n ]] && (( $(ls "$d"/data/*.hdf5 2>/dev/null | wc -l) >= n )) \
    && (( $(ls "$d"/instructions/*.json 2>/dev/null | wc -l) >= n ))
}
# Cross-job claims: any number of collect jobs, on either GPU partition, may run over the same unit list at once
# (submit to gpu_a100 and gpu_h100 and let whichever starts first do the work). A worker runs a unit only after
# creating <unit>/.claim (mkdir is atomic) with its job id inside; a unit claimed by a job still in the queue is
# skipped, a claim whose job is gone (timeout, cancel, crash) is moved aside (mv is atomic: one taker wins) and
# taken over, and the collector resumes the unit from its seed.txt and HDF5. A unit skipped because a live job held
# it is not revisited; if that job dies first, the next job or a resubmission finishes it.
job_alive() {   # $1 = job id: true while it is in this user's queue; true as well if squeue fails (never steal blind)
  local q; q=$(squeue -h -u "$USER" -o %A 2>/dev/null) || return 0
  grep -qx "$1" <<< "$q"
}
claim_unit() {  # $1 = unit dir: claim it for this job, 0 on success
  local d=$1 me="${SLURM_JOB_ID:-local}" owner
  mkdir -p "$d"
  if ! mkdir "$d/.claim" 2>/dev/null; then
    owner=$(awk '{print $1}' "$d/.claim/owner" 2>/dev/null)
    [[ -z $owner || $owner == "$me" ]] && return 1       # being claimed right now, or another slot of this job
    job_alive "$owner" && return 1
    mv "$d/.claim" "$d/.claim.stale_${owner}_$(date +%s)_$$" 2>/dev/null || return 1
    mkdir "$d/.claim" 2>/dev/null || return 1
    echo "[collect] took over $d from ended job $owner"
  fi
  echo "$me $(hostname) $$ $(date '+%F %T')" > "$d/.claim/owner"
}
release_unit() { rm -rf "$1/.claim"; }
hung_episode() {  # $1 = unit dir, $2 = config: the episode being rendered when the collector hung, or nothing
  # = the first episode < min(episode_num, seeds) with no HDF5 and not skipped (phase 2 renders in order), and only
  # if its render cache has frames, so a hang in phase 1 or between episodes never skips an episode.
  python - "$1" "$2" <<'EOF'
import json, os, sys
d, cfg = sys.argv[1], sys.argv[2]
n = next(int(l.split()[1]) for l in open(f"third_party/RoboTwin/task_config/{cfg}.yml") if l.startswith("episode_num:"))
seeds = os.path.join(d, "seed.txt")
n = min(n, len(open(seeds).read().split())) if os.path.exists(seeds) else 0
p = os.path.join(d, "skip_episodes.json")
skip = set(json.load(open(p))) if os.path.exists(p) else set()
ep = next((i for i in range(n) if str(i) not in skip and not os.path.exists(os.path.join(d, "data", f"episode{i}.hdf5"))), None)
cache = os.path.join(d, ".cache", f"episode{ep}")
print(ep if ep is not None and os.path.isdir(cache) and os.listdir(cache) else "")
EOF
}
add_skip() {      # $1 = unit dir, $2 = episode, $3 = log
  python - "$1" "$2" "$3" "${SLURM_JOB_ID:-local}" "$STALL_MIN" "$(hostname)" <<'EOF'
import json, os, sys, time
d, ep, log, job, stall, node = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
p = os.path.join(d, "skip_episodes.json")
db = json.load(open(p)) if os.path.exists(p) else {}
seeds = open(os.path.join(d, "seed.txt")).read().split()
cache = os.path.join(d, ".cache", f"episode{ep}")
db[str(ep)] = {"seed": int(seeds[ep]), "frames_cached": len(os.listdir(cache)) if os.path.isdir(cache) else 0,
               "reason": f"phase-2 render hung (no file change for {stall} min); renderer hangs are deterministic per "
                         f"scene (OIDN denoiser CUDA sync, notes/robotwin-bimodal-tasks.md 7.5)",
               "job": job, "node": node, "log": log, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(db, open(p, "w"), indent=2)
print(f"skip episode {ep} (seed {seeds[ep]}, {db[str(ep)]['frames_cached']} frames cached)")
EOF
}
# Hang handling. In the first collection three phase-2 replays hung at the same frame of the same seed on every rerun,
# on A100 and H100: the OIDN denoiser's CUDA work on one camera image never completes (stack in §7.5), so a rerun
# cannot help. A collector writes gate.jsonl after every phase-1 try and a cache frame every few seconds while
# rendering, so no file change under its unit dir for STALL_MIN minutes means it hangs: dump native stacks (eu-stack)
# and Python tracebacks (SIGABRT) into the unit log, kill it, add the episode being rendered to skip_episodes.json
# (collect_data_bimodal.py never renders a skipped episode; instruction files are numbered by scene_info key, so the
# gap does not shift them) and run the unit again, up to MAX_SKIPS times. A hang outside an episode render leaves
# the unit incomplete (a resubmission resumes it). Every stall goes to the job log and $OUT/stalled.txt.
worker() {      # $1 = slot, $2 = GPU
  local slot=$1 gpu=$2 unit t c t0 pid rc d log stalled ep attempt kids
  while true; do
    unit=$(next_unit)
    [[ -z $unit ]] && break
    read -r t c <<< "$unit"
    if unit_done "$t" "$c"; then echo "[collect] slot $slot: $t $c already complete, skipped"; continue; fi
    d=$RT/data/$t/$c; log=$OUT/${t}_${c}.log
    if ! claim_unit "$d"; then
      echo "[collect] slot $slot: $t $c claimed by job $(awk '{print $1}' "$d/.claim/owner" 2>/dev/null), skipped"; continue
    fi
    unit_done "$t" "$c" && { release_unit "$d"; echo "[collect] slot $slot: $t $c already complete, skipped"; continue; }
    for (( attempt = 0; attempt <= MAX_SKIPS; attempt++ )); do
      t0=$(date +%s)
      echo "=== attempt $attempt, slot $slot, gpu $gpu, $(hostname), $(date)" >> "$log"
      ( cd $RT && CUDA_VISIBLE_DEVICES=$gpu exec $COLLECTOR "$t" "$c" >> "../../$log" 2>&1 ) &
      pid=$!; stalled=0
      while kill -0 $pid 2>/dev/null; do
        sleep 60
        if (( $(date +%s) - t0 > STALL_MIN * 60 )) && kill -0 $pid 2>/dev/null \
           && [[ -z $(find "$d" -newermt "$(date -d "-$STALL_MIN min" '+%F %T')" -print -quit 2>/dev/null) ]]; then
          ep=$(hung_episode "$d" "$c")
          echo "[collect] slot $slot gpu $gpu: $t $c STALLED (no file change in $STALL_MIN min, episode '${ep}') at $(date)" | tee -a "$OUT/stalled.txt"
          kids=$(pgrep -P $pid | tr '\n' ' ')
          { echo "=== STALL episode '${ep}' at $(date); ps:"
            ps -o pid,ppid,pcpu,rss,etime,stat,wchan:30,cmd --pid "$(echo $pid $kids | tr -s ' ' ,)"
            if command -v eu-stack >/dev/null; then
              for p in $pid $kids; do echo "=== eu-stack -p $p"; timeout 120 eu-stack -p "$p" 2>&1 | head -400; done
            fi
            echo "=== SIGABRT (fault handler Python tracebacks follow)"; } >> "$log" 2>&1
          for p in $kids; do kill -ABRT "$p" 2>/dev/null; done; sleep 5
          kill -ABRT $pid 2>/dev/null; sleep 20
          kill -KILL $pid $kids 2>/dev/null; stalled=1
        fi
      done
      wait $pid; rc=$?
      echo "[collect] slot $slot gpu $gpu: $t $c attempt $attempt exit $rc in $(( $(date +%s) - t0 )) s at $(date)"
      (( stalled )) || break
      if [[ -z $ep ]]; then
        echo "[collect] slot $slot: $t $c hung outside an episode render, left incomplete" | tee -a "$OUT/stalled.txt"; break
      fi
      echo "[collect] slot $slot: $t $c $(add_skip "$d" "$ep" "$log")" | tee -a "$OUT/stalled.txt"
    done
    release_unit "$d"
    (( stalled )) && [[ -n $ep ]] && echo "[collect] slot $slot: $t $c hung in all $(( MAX_SKIPS + 1 )) attempts; skips recorded, unit left incomplete (a resubmission resumes it)" | tee -a "$OUT/stalled.txt"
  done
}
for s in $(seq 0 $(( SLOTS - 1 ))); do worker "$s" $(( s % NGPU )) & done
wait
echo "[collect] all collectors finished at $(date)"

# ground truth and bookkeeping to project space
for t in $TASKS; do for c in $CONFIGS; do
  src=$RT/data/$t/$c; dst=$META/$t/$c; mkdir -p "$dst"
  for f in seed.txt gate.jsonl scene_info.json skip_episodes.json; do [[ -f $src/$f ]] && cp "$src/$f" "$dst/"; done
  [[ -d $src/instructions ]] && rsync -a --delete "$src/instructions/" "$dst/instructions/"
  n_h5=$(ls $src/data/*.hdf5 2>/dev/null | wc -l); n_seed=$(wc -w < $src/seed.txt 2>/dev/null || echo 0)
  n_skip=0; [[ -f $src/skip_episodes.json ]] && n_skip=$(grep -c '"seed"' "$src/skip_episodes.json")
  echo "[collect] $t $c: seeds=$n_seed hdf5=$n_h5 skipped=$n_skip"
done; done | tee "$OUT/counts.txt"
python $RT/script/bimodal_gate_report.py $RT/data --out "$OUT/gate_report.md"
echo "[collect] done at $(date): $OUT/gate_report.md"
