#!/bin/bash
#SBATCH --job-name=probe-loader-mem
#SBATCH --account=gus26036
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:20:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# Host-memory probe of the FM training data path (CPU, no model): faster-wams notes/flexpi-flowmap-streams.md, the
# FM 3-epoch host OOM of 2026-12-08. The small --mem is deliberate: it shows whether the loader's resident memory can
# be reclaimed at the cgroup limit (see scripts/probe_loader_host_memory.py).
#   sbatch scripts/slurm/probe_loader_host_memory.sbatch OUTPUT_JSONL [--code-root DIR] [probe args]
# --code-root: the source tree to import (default this checkout; a run's frozen code/ tests exactly what it trained).
# An exported CODE_ROOT does not reach the job here (probe 30368290 imported this checkout), hence the argument.
set -uo pipefail
out="${1:?Pass the output JSONL path}"; shift
code_root="$PWD"
if [[ "${1:-}" = --code-root ]]; then code_root="$2"; shift 2; fi
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
source ../env_flexpi.sh
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$code_root/flowmap_core/src:$code_root/src:${PYTHONPATH:-}"
echo "code_root $code_root"
echo "node $(hostname) $(date)"; cat /proc/self/cgroup
python scripts/probe_loader_host_memory.py --output "$out" "$@"
echo "done rc=$? $(date)"
