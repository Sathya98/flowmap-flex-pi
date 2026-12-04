#!/bin/bash
#SBATCH --job-name=fm-bimodal-cache
#SBATCH --account=gus26036
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/slurm-%x-%j.out
#SBATCH --error=slurm_logs/slurm-%x-%j.out
# FlexPi text embeddings + latent cache of the six bimodal RoboTwin variants (faster-wams/notes/robotwin-bimodal-tasks.md
# §2.3), in the geometry of data/latent_cache/robotwin_s8_v1 (configs/flowmap_robotwin_bimodal_cache.yaml =
# flowmap_robotwin_base with the dataset dir and text dir swapped; window stride 8 as the base cache).
#   1. umT5 embeddings of every prompt of the new dataset into its own .pt dir (torchrun over the GPUs), then a
#      second pass that must find nothing left to encode (gate: every tasks.jsonl string resolves);
#   2. cache_latents.py init (one GPU), encode with one process per GPU (CUDA_VISIBLE_DEVICES per rank, so it
#      also runs as a hold run, whose srun shim shows every GPU to every task), verify.
# Resumable: init and the text pass skip what exists; encode continues from the done flags.
# Arguments (the environment does not reach a hold run): [--out DIR] [--limit N] [hydra overrides for init and
# the text pass, e.g. for a smoke test data.train.dataset_dirs=[X] data.val.dataset_dirs=[X]
# data.train.text_embedding_cache_dir=Y data.val.text_embedding_cache_dir=Y]
#   ../tools/hold/hold_run.sh scripts/slurm/robotwin_bimodal_cache.sbatch
# Split into small jobs that start sooner on a full partition (--stage; default all = the steps above in one job):
#   text-init (text pass + gate + init, 1 GPU) -> encode --rank R --world W (one rank per 1-GPU job, afterok text-init;
#   ranks own disjoint window ranges and resume from the done flags) -> verify (afterok every rank). E.g.
#   sbatch --gpus-per-node=1 --cpus-per-task=16 --mem=120G --time=04:00:00 <this> --config C --out O --stage text-init
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Submit from the flowmap-flex-pi root' >&2; exit 2; }
CFG=flowmap_robotwin_bimodal_cache
out=$PWD/data/latent_cache/robotwin_bimodal_s8_v1 limit=0 overrides=() stage=all rank='' world=''
while (( $# )); do
  case $1 in
    --out) out=$(realpath -m "$2"); shift 2 ;;
    --config) CFG=$2; shift 2 ;;   # e.g. flowmap_robotwin34_bimodal_cache (34-D, preview layout); pass --out too
    --limit) limit=$2; shift 2 ;;
    --stage) stage=$2; shift 2 ;;  # all | text-init | encode | verify
    --rank) rank=$2; shift 2 ;;    # --stage encode
    --world) world=$2; shift 2 ;;  # --stage encode
    *=*) overrides+=("$1"); shift ;;
    *) echo "bad argument: $1" >&2; exit 2 ;;
  esac
done
source ../env_flexpi.sh
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 COLUMNS=200
mkdir -p slurm_logs
NGPU=$(nvidia-smi -L | wc -l)
cpus=${SLURM_CPUS_PER_TASK:-$(nproc)}
log=slurm_logs/fm-bimodal-cache-${SLURM_JOB_ID:-local}
case $stage in
  all|text-init|verify) ;;
  encode) [[ $rank =~ ^[0-9]+$ && $world =~ ^[0-9]+$ ]] && (( rank < world )) || { echo "--stage encode needs --rank R --world W, R < W" >&2; exit 2; } ;;
  *) echo "bad --stage $stage" >&2; exit 2 ;;
esac
echo "[cache] stage=$stage${rank:+ rank=$rank/$world} out=$out config=$CFG overrides=[${overrides[*]}] limit=$limit gpus=$NGPU cpus=$cpus rev=$(git rev-parse --short HEAD) $(hostname) $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1

if [[ $stage == all || $stage == text-init ]]; then
# 1. text embeddings (new prompts only; the base cache dir is not touched)
torchrun --standalone --nproc_per_node="$NGPU" scripts/precompute_text_embeds.py --config-name "$CFG" "${overrides[@]}"
CUDA_VISIBLE_DEVICES=0 python scripts/precompute_text_embeds.py --config-name "$CFG" "${overrides[@]}" > "$log-text-check.log" 2>&1
# the rich logger wraps lines, so match on the log with whitespace collapsed
gate=$(tr -s ' \n' ' ' < "$log-text-check.log" | grep -oE "fully cached prompts=[0-9]+, prompts to encode=[0-9]+" | tail -1)
echo "[cache] text check: ${gate:-no summary line}"
[[ $gate =~ prompts=[1-9][0-9]*,\ prompts\ to\ encode=0$ ]] || { echo "[cache] text gate FAILED" >&2; exit 1; }
echo "[cache] text gate passed at $(date)"

# 2. latents
if [[ ! -f $out/manifest.json ]]; then
  CUDA_VISIBLE_DEVICES=0 python scripts/cache_latents.py init --out "$out" --config-name "$CFG" --window-stride 8 \
    "${overrides[@]}"
fi
fi   # text-init

if [[ $stage == encode ]]; then
  [[ -f $out/manifest.json ]] || { echo "[cache] $out has no manifest: run --stage text-init first" >&2; exit 2; }
  python scripts/cache_latents.py encode --out "$out" --rank "$rank" --world "$world" \
    --num-workers $(( cpus - 2 )) --batch-size 4 --limit "$limit"
  echo "[cache] encode rank $rank/$world done at $(date)"
fi

if [[ $stage == all ]]; then
pids=()
for (( r = 0; r < NGPU; r++ )); do
  CUDA_VISIBLE_DEVICES=$r python scripts/cache_latents.py encode --out "$out" --rank $r --world $NGPU \
    --num-workers $(( cpus / NGPU - 2 )) --batch-size 4 --limit "$limit" > "$log-encode-r$r.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=$?; done
echo "[cache] encode finished (last nonzero exit: $rc) at $(date)"; tail -n 2 "$log"-encode-r*.log
(( rc == 0 )) || exit $rc
fi   # all: encode

if [[ $stage == all || $stage == verify ]]; then
CUDA_VISIBLE_DEVICES=0 python scripts/cache_latents.py verify --out "$out" --samples 64
du -sh "$out"
echo "[cache] done at $(date)"
fi
