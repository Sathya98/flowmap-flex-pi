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
# Data collection of the six bimodal RoboTwin variants (faster-wams/notes/robotwin-bimodal-tasks.md §2.1, C1+C2).
# Work unit = (task, shard config): 8 randomized shards bimodal_randomized_s0..s7 + 2 clean shards
# bimodal_clean_s0..s1, 25 episodes each, disjoint seed ranges (task_config/*_s*.yml, seed_start). One gated
# collector (script/collect_data_bimodal.py) per unit; NGPU * PARALLEL_PER_GPU worker slots, each bound to one GPU,
# pull units from a shared queue, longest task first. P0 probe 28816147: rendering is GPU ray-tracing bound,
# ~0.42 s per 3-camera frame on an A100 (spp 32), so ~1.3 s per frame with 3 collectors per GPU and ~2.4
# frames/s per A100 overall; one collector per task would need ~33 h for blocks_ranking alone. Whole set:
# ~345k frames, ~10 h of render on 4 A100 plus the gate (notes/robotwin-bimodal-tasks.md §7.1).
# Resumable: a collector continues from its seed.txt and skips existing HDF5 episodes; resubmit after a timeout
# (units already complete are skipped without starting a collector; logs are appended).
# Output under third_party/RoboTwin/data -> /scratch-shared/sbhethanabhotl1/robotwin_bimodal/raw/<task>/<shard>/
# (14-day purge); at the end the ground truth (seed.txt, gate.jsonl, scene_info.json, instructions/) is copied to
# data/robotwin_bimodal_v1_meta/<task>/<shard>/ in project space and the gate report to
# runs/diagnostics/bimodal_collect_<jobid>/.
#   sbatch scripts/slurm/robotwin_bimodal_collect.sbatch
#   sbatch --export=ALL,CONFIGS="bimodal_clean_s0",TASKS="click_bell_either",PARALLEL_PER_GPU=4 ...
# GPU: A100 (user, 2026-11-01). Memory caps the collectors at 3 per 40 GB A100 (4-6 GB each, ~8 GB while cuRobo
# builds; 72 CPUs / 12 = 6 per collector); throughput is set by the GPU ray tracing (spp 32 kept, user
# 2026-11-02), so more GPUs, not more collectors per GPU, shorten the run.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
source ../env_flexpi_robotwin.sh
export OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore::UserWarning
export BIMODAL_MAX_TRIES="${BIMODAL_MAX_TRIES:-100}"  # per 25-episode shard; a variant at G0 >= 0.9 needs ~28. Guards a collapse
STALL_MIN="${STALL_MIN:-45}"  # minutes without any file change under a unit dir before its collector is killed
STALL_RETRIES="${STALL_RETRIES:-1}"  # times a stalled unit is put back on the queue within this job
# longest first (frames per episode x branches in the gate), so the long units are not the stragglers
TASKS="${TASKS:-put_two_bottles_dustbin blocks_ranking_rgb_anyorder handover_block_or_direct place_empty_cup_sides move_can_pot_sides click_bell_either}"
CONFIGS="${CONFIGS:-$(printf 'bimodal_randomized_s%d ' 0 1 2 3 4 5 6 7) bimodal_clean_s0 bimodal_clean_s1}"
PARALLEL_PER_GPU="${PARALLEL_PER_GPU:-3}"
NGPU=$(nvidia-smi -L | wc -l)
SLOTS=$(( NGPU * PARALLEL_PER_GPU ))
OUT="runs/diagnostics/bimodal_collect_${SLURM_JOB_ID:-local}"
META="data/robotwin_bimodal_v1_meta"
mkdir -p "$OUT" slurm_logs
git rev-parse HEAD > "$OUT/git_commit.txt"
RT=third_party/RoboTwin
[[ -L $RT/data ]] || ln -s /scratch-shared/sbhethanabhotl1/robotwin_bimodal/raw "$RT/data"
nvidia-smi --query-gpu=name,memory.total --format=csv
QUEUE="$OUT/queue.txt"
: > "$QUEUE"
for t in $TASKS; do for c in $CONFIGS; do
  [[ -f $RT/task_config/$c.yml ]] || { echo "missing task_config/$c.yml" >&2; exit 2; }
  echo "$t $c" >> "$QUEUE"
done; done
echo "[collect] $(wc -l < "$QUEUE") units, tasks=[$TASKS] configs=[$CONFIGS] gpus=$NGPU slots=$SLOTS max_tries=$BIMODAL_MAX_TRIES stall_min=$STALL_MIN stall_retries=$STALL_RETRIES out=$OUT rev=$(git rev-parse --short HEAD) start=$(date)"

next_unit() {   # pop the first line of the queue under a lock
  flock "$QUEUE.lock" bash -c 'line=$(head -n 1 "$1"); [[ -n $line ]] && sed -i 1d "$1"; echo "$line"' _ "$QUEUE"
}
unit_done() {   # $1 = task, $2 = config: all episodes rendered and all instruction files written
  local d=$RT/data/$1/$2 n
  n=$(awk '/^episode_num:/{print $2}' "$RT/task_config/$2.yml")
  # episodes in skip_episodes.json are never rendered (robotwin_bimodal_fix.sbatch)
  [[ -n $n && -f $d/skip_episodes.json ]] && n=$(( n - $(grep -c '"seed"' "$d/skip_episodes.json") ))
  [[ -n $n ]] && (( $(ls "$d"/data/*.hdf5 2>/dev/null | wc -l) >= n )) \
    && (( $(ls "$d"/instructions/*.json 2>/dev/null | wc -l) >= n ))
}
# Stall watchdog: a collector writes gate.jsonl after every phase-1 try and a cache frame every few seconds while
# rendering, so no file change under its unit dir for STALL_MIN minutes means it hangs. 28828791: the replay of
# handover_block_or_direct randomized_s0 episode 6 (seed 9) stopped at frame 24 and spun at full CPU for 2 h
# (killed by hand); randomized_s7 ep 3 and put_two_bottles_dustbin randomized_s4 ep 24 hung the same way and were cut
# by the time limit. The three stopped at different steps (~360, ~1485, ~120) on GPUs 2, 2, 0, and the gate ran the
# same seeds without rendering, so the hang looks like a render-side lockup, not the trajectory. A killed unit keeps
# what it wrote and is put back on the queue up to STALL_RETRIES times; a fresh collector resumes it (a re-rendered
# episode clears its cache dir at frame 0). STALLED and requeue lines go to the job log and $OUT/stalled.txt.
worker() {      # $1 = slot, $2 = GPU
  local slot=$1 gpu=$2 unit t c t0 pid rc d stalled n
  while true; do
    unit=$(next_unit)
    [[ -z $unit ]] && break
    read -r t c <<< "$unit"
    if unit_done "$t" "$c"; then echo "[collect] slot $slot: $t $c already complete, skipped"; continue; fi
    t0=$(date +%s); d=$RT/data/$t/$c
    ( cd $RT && CUDA_VISIBLE_DEVICES=$gpu exec python script/collect_data_bimodal.py "$t" "$c" >> "../../$OUT/${t}_${c}.log" 2>&1 ) &
    pid=$!; stalled=0
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      if (( $(date +%s) - t0 > STALL_MIN * 60 )) && kill -0 $pid 2>/dev/null \
         && [[ -z $(find "$d" -newermt "$(date -d "-$STALL_MIN min" '+%F %T')" -print -quit 2>/dev/null) ]]; then
        echo "[collect] slot $slot gpu $gpu: $t $c STALLED (no file change in $STALL_MIN min), killing pid $pid at $(date)"
        kill -TERM $pid; sleep 30; kill -KILL $pid 2>/dev/null; stalled=1
      fi
    done
    wait $pid; rc=$?
    echo "[collect] slot $slot gpu $gpu: $t $c exit $rc in $(( $(date +%s) - t0 )) s at $(date)"
    if (( stalled )); then
      n=$(flock "$QUEUE.lock" bash -c 'touch "$1"; n=$(grep -cxF "$3" "$1"); echo "$3" >> "$1"
          (( n < $4 )) && echo "$3" >> "$2"; echo $n' _ "$OUT/stalled.txt" "$QUEUE" "$t $c" "$STALL_RETRIES")
      if (( n < STALL_RETRIES )); then echo "[collect] slot $slot: $t $c requeued (stall $(( n + 1 )) of max $(( STALL_RETRIES + 1 )))"
      else echo "[collect] slot $slot: $t $c stalled $(( n + 1 )) times, left incomplete"; fi
    fi
  done
}
for s in $(seq 0 $(( SLOTS - 1 ))); do worker "$s" $(( s % NGPU )) & done
wait
echo "[collect] all collectors finished at $(date)"

# ground truth and bookkeeping to project space
for t in $TASKS; do for c in $CONFIGS; do
  src=$RT/data/$t/$c; dst=$META/$t/$c; mkdir -p "$dst"
  for f in seed.txt gate.jsonl scene_info.json; do [[ -f $src/$f ]] && cp "$src/$f" "$dst/"; done
  [[ -d $src/instructions ]] && rsync -a --delete "$src/instructions/" "$dst/instructions/"
  n_h5=$(ls $src/data/*.hdf5 2>/dev/null | wc -l); n_seed=$(wc -w < $src/seed.txt 2>/dev/null || echo 0)
  echo "[collect] $t $c: seeds=$n_seed hdf5=$n_h5"
done; done | tee "$OUT/counts.txt"
python $RT/script/bimodal_gate_report.py $RT/data --out "$OUT/gate_report.md"
echo "[collect] done at $(date): $OUT/gate_report.md"
