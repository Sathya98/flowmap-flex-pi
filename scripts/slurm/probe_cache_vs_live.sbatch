#!/bin/bash -l
#SBATCH --job-name=fm-probe-cache-live
#SBATCH --account=gus26036
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=00:40:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# scripts/probe_cache_vs_live.py on a few clips of an existing sample-spread bank (its clips.json).
#   sbatch --export=ALL,BANK=runs/diagnostics/sample_spread_smoke_28803439 scripts/slurm/probe_cache_vs_live.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ../env_flexpi_robotwin.sh
cd "$FLEXPI_ROOT"
export PYTHONPATH="$FLEXPI_ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
BANK="${BANK:?BANK (a bank dir with clips.json)}"
CLIP_IDS="${CLIP_IDS:-1,3,4,5}"
STEPS="${STEPS:-1}"
FM_CKPT="${FM_CKPT:-checkpoints/released/flexpi-robotwin/checkpoints/weights/step_048060.pt}"
LMD_CKPT="${LMD_CKPT:-runs/flowmap_fulljoint/robotwin_lmd_grid_s42_20260926/checkpoints/weights/ema_0.995/step_001631.pt}"
OUT="runs/diagnostics/probe_cache_vs_live_${SLURM_JOB_ID}"
python -u scripts/probe_cache_vs_live.py --bank "$BANK" --clip-ids "$CLIP_IDS" --steps "$STEPS" \
    --spec "lmd=$LMD_CKPT" --spec "fm=$FM_CKPT" --out "$OUT" 2>&1 | grep -v "Generating train split\|Downloading data"
echo "[probe] done: $OUT/probe.json"
