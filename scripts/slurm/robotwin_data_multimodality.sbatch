#!/bin/bash -l
#SBATCH --job-name=fm-data-multimodality
#SBATCH --account=gus26036
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# scripts/robotwin_data_multimodality.py over the whole RoboTwin latent cache (CPU only; reads ~8 GB of first-frame
# latents and the action/proprio arrays). Output: runs/diagnostics/data_multimodality_<jobid>/{README.md,csv,png,json}.
#   sbatch scripts/slurm/robotwin_data_multimodality.sbatch                           # all 550 episodes per task
#   sbatch --export=ALL,EPISODE_SLICE=500:550 scripts/slurm/robotwin_data_multimodality.sbatch   # the 50 clean ones
#   knobs: TASKS (comma list), KINDS (default pointmap_latents,video_latents,dino), EPISODE_SLICE (a:b)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ../env_flexpi_robotwin.sh
cd "$FLEXPI_ROOT"
export PYTHONPATH="$FLEXPI_ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
OUT="runs/diagnostics/data_multimodality_${SLURM_JOB_ID}"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/git_commit.txt"
cp scripts/robotwin_data_multimodality.py "$OUT/robotwin_data_multimodality.py.snapshot"
python -u scripts/robotwin_data_multimodality.py --out "$OUT" ${TASKS:+--tasks "$TASKS"} ${KINDS:+--kinds "$KINDS"} \
    ${EPISODE_SLICE:+--episode-slice "$EPISODE_SLICE"}
echo "[data-multimodality] done: $OUT/README.md"
