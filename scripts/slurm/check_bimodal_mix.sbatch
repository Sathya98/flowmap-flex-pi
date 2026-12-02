#!/bin/bash
#SBATCH --job-name=check-bimodal-mix
#SBATCH --account=gus26036
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# Real-data checks of the "replace the six base tasks by the bimodal variants" datasets (faster-wams/notes/
# robotwin-bimodal-tasks.md §2.3), CPU only, no model: FlexPi data.latent_cache_mix (scripts/check_latent_cache_mix.py,
# also shows the old 50-task path unchanged) and the FLUX mixed_windows plug (faster-flux-action/scripts/
# check_mixed_windows.py).
#   ../tools/hold/hold_run.sh -g 0 -c 16 -m 160G scripts/slurm/check_bimodal_mix.sbatch
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
rc=0
echo "=== FlexPi data.latent_cache_mix $(date)"
( source ../env_flexpi.sh && PYTHONPATH="$PWD/src:${PYTHONPATH:-}" python scripts/check_latent_cache_mix.py ) || rc=1
echo "=== FLUX mixed_windows $(date)"
( cd ../faster-flux-action && source ../env_flux.sh && PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
    python scripts/check_mixed_windows.py configs/robotwin/fm_tshape_3ep_bimodal_replace.json ) || rc=1
echo "=== done rc=$rc $(date)"
exit $rc
