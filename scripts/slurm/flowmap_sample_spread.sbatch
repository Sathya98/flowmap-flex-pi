#!/bin/bash -l
#SBATCH --job-name=fm-sample-spread
#SBATCH --account=gus26036
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# Stage A of faster-wams/notes/flowmap-sample-spread-tests.md: the seed spread of one-step FM,
# multi-step FM and flow-map samplers on cached RoboTwin clips of the hard and control tasks,
# with decoded head-camera video grids, then the CPU report into faster-wams/media/sample_spread/.
#
#   sbatch scripts/slurm/flowmap_sample_spread.sbatch            # full run (4 GPU shards)
#   sbatch --export=ALL,SMOKE=1 --gpus-per-node=1 --cpus-per-task=16 --mem=120G --time=00:45:00 \
#       scripts/slurm/flowmap_sample_spread.sbatch              # 2 tasks, 4 clips, 4 seeds, 1 GPU
#
# Env knobs (sbatch here does not forward the submitting shell's variables: pass them with
# --export=ALL,VAR=value): TASKS, CLIPS_PER_TASK (24), SEEDS (8), SAMPLERS, FM_CKPT, LMD_CKPT,
# NUM_GPUS (the allocation's GPU count), BANK (runs/diagnostics/sample_spread_<jobid>),
# MEDIA (../media/sample_spread/<date>_<jobid>).
# Measured (job 28802951, H100, 2 clips x 8 seeds per batch): 0.9 s per NFE, so one clip costs
# ~37 s over the default samplers (fm 39 NFE + lmd 40 NFE); 24 clips x 14 tasks on 4 GPUs ~1.2 h.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
source ../env_flexpi_robotwin.sh          # torch 2.7.1 + cv2 + matplotlib; FFmpeg module
cd "$FLEXPI_ROOT"
export PYTHONPATH="$FLEXPI_ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

HARD="handover_block,put_bottles_dustbin,stack_blocks_three,put_object_cabinet,place_fan,beat_block_hammer,place_cans_plasticbox,hanging_mug,place_bread_basket,open_microwave"
CONTROL="grab_roller,click_bell,stack_blocks_two,press_stapler"
TASKS="${TASKS:-$HARD,$CONTROL}"
CLIPS_PER_TASK="${CLIPS_PER_TASK:-24}"
SEEDS="${SEEDS:-8}"
FM_CKPT="${FM_CKPT:-checkpoints/released/flexpi-robotwin/checkpoints/weights/step_048060.pt}"
LMD_CKPT="${LMD_CKPT:-runs/flowmap_fulljoint/robotwin_lmd_grid_s42_20260926/checkpoints/weights/ema_0.995/step_001631.pt}"
SAMPLERS="${SAMPLERS:---sampler fm-euler:1,2,4,32 --sampler lmd-map:1,2,4 --sampler lmd-euler:1,32}"
allocated=$(nvidia-smi -L 2>/dev/null | wc -l)
NUM_GPUS="${NUM_GPUS:-$allocated}"
(( NUM_GPUS <= allocated )) || { echo "[sample-spread] NUM_GPUS=$NUM_GPUS but only $allocated GPU(s) allocated; using $allocated"; NUM_GPUS=$allocated; }
BANK="${BANK:-runs/diagnostics/sample_spread_${SLURM_JOB_ID}}"
MEDIA="${MEDIA:-../media/sample_spread/$(date +%Y%m%d)_${SLURM_JOB_ID}}"
T50_DIR="${T50_DIR:-/scratch-shared/faster-wams/flowmap-flex-pi/evaluate_results/robotwin}"
if [[ "${SMOKE:-0}" == 1 ]]; then
  TASKS="handover_block,click_bell"; CLIPS_PER_TASK=4; SEEDS=4; NUM_GPUS=1
  BANK="runs/diagnostics/sample_spread_smoke_${SLURM_JOB_ID}"; MEDIA="../media/sample_spread/smoke_${SLURM_JOB_ID}"
  SAMPLERS="--sampler fm-euler:1,4 --sampler lmd-map:1 --sampler lmd-euler:1"
  DECODE_RANK="--decode-rank-sampler fm-euler:4"
fi
[[ -f "$FM_CKPT" && -f "$LMD_CKPT" ]] || { echo "missing checkpoint: $FM_CKPT or $LMD_CKPT" >&2; exit 2; }
echo "[sample-spread] rev=$(git rev-parse --short HEAD) bank=$BANK media=$MEDIA tasks=[$TASKS] clips/task=$CLIPS_PER_TASK seeds=$SEEDS gpus=$NUM_GPUS"
echo "[sample-spread] samplers: $SAMPLERS"
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p "$BANK"
git rev-parse HEAD > "$BANK/git_commit.txt"; git diff > "$BANK/git_diff.patch" || true
cp scripts/flowmap_sample_spread.py "$BANK/flowmap_sample_spread.py.snapshot"

# The metric networks (LPIPS, Inception, I3D) against their own identities and pytorch-fid's CLI, ~2 min on one GPU.
CUDA_VISIBLE_DEVICES=0 python -u scripts/check_video_metrics.py --out "$BANK/check_video_metrics" > "$BANK/check_video_metrics.log" 2>&1 \
  || { echo "[sample-spread] check_video_metrics failed; see $BANK/check_video_metrics.log" >&2; tail -20 "$BANK/check_video_metrics.log"; exit 1; }
tail -1 "$BANK/check_video_metrics.log"

[[ -f "$BANK/clips.json" ]] || python -u scripts/flowmap_sample_spread.py select --bank "$BANK" --tasks "$TASKS" --clips-per-task "$CLIPS_PER_TASK"

pids=()
for ((i = 0; i < NUM_GPUS; i++)); do
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$i python -u scripts/flowmap_sample_spread.py sample --bank "$BANK" --shard "$i/$NUM_GPUS" \
      --seeds "$SEEDS" --spec "fm=$FM_CKPT" --spec "lmd=$LMD_CKPT" $SAMPLERS ${DECODE_RANK:-} \
      > "$BANK/shard_${i}of${NUM_GPUS}.log" 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
grep -h "peak GPU memory\|Traceback\|Error" "$BANK"/shard_*.log || true
[[ $status == 0 ]] || { echo "[sample-spread] a shard failed; see $BANK/shard_*.log" >&2; exit 1; }

python -u scripts/flowmap_sample_spread.py report --bank "$BANK" --media "$MEDIA" --t50-dir "$T50_DIR"
echo "[sample-spread] done: $MEDIA/README.md"
