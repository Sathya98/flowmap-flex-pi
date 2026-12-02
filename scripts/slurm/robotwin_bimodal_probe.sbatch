#!/bin/bash -l
#SBATCH --job-name=fm-bimodal-probe
#SBATCH --account=gus26036
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# P0 probe of the six bimodal RoboTwin variants (faster-wams/notes/robotwin-bimodal-tasks.md §2.1, gate G0):
# phase 1 with the both-branch gate on 20 seeds per variant (task_config bimodal_probe), then phase 2 rendering
# of 5 episodes per variant (bimodal_probe_render) so the HDF5 path and the instruction templates are exercised.
# Output: third_party/RoboTwin/data_probe -> /scratch-shared/sbhethanabhotl1/robotwin_bimodal/probe, report in
# runs/diagnostics/bimodal_probe_<jobid>/.
# GPU: the simulator needs no H100; memory is the limit (a collector is 4-6 GB, ~8 GB while cuRobo builds), so a
# 40 GB A100 takes PARALLEL_PER_GPU=3 collectors; the six tasks spread round-robin over the allocated GPUs.
#   sbatch scripts/slurm/robotwin_bimodal_probe.sbatch                      # 2 A100, 3 collectors each
#   sbatch --export=ALL,TASKS="click_bell_either place_empty_cup_sides" ...
#   sbatch --partition=gpu_h100 --gpus-per-node=1 --export=ALL,PARALLEL_PER_GPU=6 ...
# Second probe after fixes (new save paths <task>/bimodal_probe2*, every branch run on every scene):
#   sbatch --export=ALL,TASKS="put_two_bottles_dustbin place_empty_cup_sides handover_block_or_direct move_can_pot_sides",\
#     PROBE_CFG=bimodal_probe2,RENDER_CFG=bimodal_probe2_render,BIMODAL_FAIL_FAST=0 scripts/slurm/robotwin_bimodal_probe.sbatch
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
source ../env_flexpi_robotwin.sh
export OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore::UserWarning
TASKS="${TASKS:-click_bell_either put_two_bottles_dustbin place_empty_cup_sides handover_block_or_direct move_can_pot_sides blocks_ranking_rgb_anyorder}"
PARALLEL_PER_GPU="${PARALLEL_PER_GPU:-3}"
PROBE_CFG="${PROBE_CFG:-bimodal_probe}"            # phase-1 gate config (20 seeds)
RENDER_CFG="${RENDER_CFG-bimodal_probe_render}"    # phase-2 render config; set but empty = skip
export BIMODAL_FAIL_FAST="${BIMODAL_FAIL_FAST:-1}"  # 0 = run every branch even after one failed
export BIMODAL_MAX_TRIES="${BIMODAL_MAX_TRIES:-60}"   # stop a collapsed variant after 60 seeds (probe 28820423 looped)
NGPU=$(nvidia-smi -L | wc -l)
PARALLEL=$(( NGPU * PARALLEL_PER_GPU ))
OUT="runs/diagnostics/bimodal_probe_${SLURM_JOB_ID}"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/git_commit.txt"
RT=third_party/RoboTwin
[[ -L $RT/data_probe ]] || ln -s /scratch-shared/sbhethanabhotl1/robotwin_bimodal/probe "$RT/data_probe"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "[probe] tasks=[$TASKS] cfg=$PROBE_CFG render=${RENDER_CFG:-none} fail_fast=$BIMODAL_FAIL_FAST max_tries=$BIMODAL_MAX_TRIES gpus=$NGPU parallel=$PARALLEL out=$OUT rev=$(git rev-parse --short HEAD) start=$(date)"

run_phase() {   # $1 = task_config; runs every task, PARALLEL at a time, round-robin over GPUs, one log each
  local cfg=$1 n=0
  for t in $TASKS; do
    ( cd $RT && CUDA_VISIBLE_DEVICES=$(( n % NGPU )) python script/collect_data_bimodal.py "$t" "$cfg" > "../../$OUT/${t}_${cfg}.log" 2>&1
      echo "[probe] $t $cfg exit $? at $(date)" ) &
    n=$((n+1))
    if (( n % PARALLEL == 0 )); then wait; fi
  done
  wait
}
T0=$(date +%s); run_phase "$PROBE_CFG"; echo "[probe] phase-1 gate done in $(( $(date +%s)-T0 )) s"
if [[ -n $RENDER_CFG ]]; then
  T1=$(date +%s); run_phase "$RENDER_CFG"; echo "[probe] phase-2 render probe done in $(( $(date +%s)-T1 )) s"
fi
python $RT/script/bimodal_gate_report.py $RT/data_probe --out "$OUT/gate_report.md"
for t in $TASKS; do
  d=$RT/data_probe/$t/${RENDER_CFG:-none}
  [[ -d $d/instructions ]] && { echo "== $t sample instructions"; python -c "import json,glob; f=sorted(glob.glob('$d/instructions/*.json'))[0]; d=json.load(open(f)); print(d['seen'][:3]); print(d['unseen'][:2])"; }
  ls $d/data 2>/dev/null | head -3
done | tee "$OUT/render_probe_files.txt"
for t in $TASKS; do [[ -f $RT/data_probe/$t/$PROBE_CFG/gate.jsonl ]] && cp $RT/data_probe/$t/$PROBE_CFG/gate.jsonl "$OUT/gate_$t.jsonl"; done
echo "[probe] done at $(date): $OUT/gate_report.md"
