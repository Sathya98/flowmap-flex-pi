#!/bin/bash
#SBATCH --job-name=fm-stream-measure
#SBATCH --account=gus26036
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# M1-M3 of faster-wams notes/flexpi-flowmap-streams.md §9 in one job (scripts/stream_measurements.py): per-stream FM
# loss and x0 recoverability vs noise level, and per-stream gradient norms / cosines for the FM loss and both LSD
# branches. Default: the LSD preview config, i.e. the pretrain preview step_190000 on robotwin34_preview_s8_v1.
# H100 because the LSD off-diagonal branch runs the config's TVM attention JVP (no A100 build); on A100 add
# model.flow_map.jvp_attention=explicit.
#
#   sbatch scripts/slurm/stream_measurements.sbatch [CONFIG_NAME] [--checkpoint PATH] [--windows N] [hydra overrides]
set -euo pipefail
config_name="${1:-flowmap_robotwin_preview_lsd}"
shift $(( $# > 0 ? 1 : 0 ))
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
source ../env_flexpi.sh
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
out="runs/diagnostics/stream_measurements_${SLURM_JOB_ID:-manual}"
mkdir -p "$out/code"
cp scripts/stream_measurements.py scripts/slurm/stream_measurements.sbatch "$out/code/"
git rev-parse HEAD > "$out/code/git_commit.txt"
git status --short -- src flowmap_core scripts/stream_measurements.py > "$out/code/git_status.txt"
git diff -- src flowmap_core > "$out/code/uncommitted.diff"
nvidia-smi --query-gpu=name,memory.total --format=csv > "$out/gpu.csv"
echo "stream measurements: config=$config_name out=$out args=$* start=$(date)"
srun --ntasks=1 python scripts/stream_measurements.py --config-name "$config_name" --out "$out" "$@"
echo "done $(date)"
