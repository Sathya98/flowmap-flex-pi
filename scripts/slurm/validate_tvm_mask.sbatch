#!/bin/bash
#SBATCH --job-name=validate-tvm-mask
#SBATCH --account=gus26036
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# GPU validation of the in-kernel attention mask of the TVM kernels (jvp_kernel_analysis/validate_tvm_mask.py):
# the unmasked path bit-identical to the vendored kernels, masked accuracy against FP64, timing against the
# row-group path. One GPU, no model, no data.
#   sbatch scripts/slurm/validate_tvm_mask.sbatch [extra args, e.g. --skip timing]
#   [hold] ../tools/hold/hold_run.sh -g 1 scripts/slurm/validate_tvm_mask.sbatch
set -euo pipefail
# Runs from the submit directory: the checkout (or worktree) root; the env scripts sit next to it.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm && -d flowmap_core/src ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
source ../env_flexpi.sh
# This checkout's flowmap_core, not the editable install of another one.
export PYTHONPATH="$PWD/flowmap_core/src:$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
mkdir -p slurm_logs
out="runs/diagnostics/tvm_mask_validation_${SLURM_JOB_ID}"
echo "validate_tvm_mask: checkout=$PWD revision=$(git rev-parse --short HEAD) out=$out extra=$*"
python -c "import flowmap_core; print('flowmap_core from', flowmap_core.__file__)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun --ntasks=1 python jvp_kernel_analysis/validate_tvm_mask.py --out "$out" "$@"
