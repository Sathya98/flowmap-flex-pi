#!/bin/bash -l
#SBATCH --job-name=fp-lsd-timing
#SBATCH --account=gus26036
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=02:00:00
#SBATCH --output=runs/diagnostics/lsd_flex_timing_tvm_masked_20261210/slurm-%j.out
#SBATCH --error=runs/diagnostics/lsd_flex_timing_tvm_masked_20261210/slurm-%j.out
# Trainer-level timing of the in-kernel attention mask (flow_map.jvp_attention: tvm_masked, branch tvm-mask)
# against the row-group path (tvm) on the flex-joint LSD recipe
# (configs/flowmap_robotwin_preview_lsd_bimodal_v2_streams), 4 x H100, global batch 192. Real trainer, real data
# and init, ZeRO-2; three updates per setting through the FLEXPI_STEP_TIMING harness (exits without a checkpoint);
# no eval, no W&B. Runs from the tvm-mask worktree (data, checkpoints and runs/flowmap_preview are links to the
# main checkout). The reference in the main checkout: runs/diagnostics/lsd_bimodal_flex_timing_20261210
# (3 x 16 row groups: 26.0 s in the third update, 81.8 GiB; 4 x 12: out of memory).
#   [hold] ../tools/hold/hold_run.sh runs/diagnostics/lsd_flex_timing_tvm_masked_20261210/timing.sbatch [SETTINGS...]
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d scripts/slurm ]] || { echo 'Launch from the flowmap-flex-pi root' >&2; exit 2; }
source ../env_flexpi.sh
export PYTHONPATH="$PWD/flowmap_core/src:$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800 NCCL_DEBUG=WARN
unset WANDB_API_KEY WANDB_ENTITY WANDB_USERNAME WANDB_RUN_ID WANDB_SWEEP_ID
export WANDB_MODE=disabled FLEXPI_STEP_TIMING=1 FLEXPI_GRAD_TRACE=1
# NAME@sN (e.g. mb3_tvm@s42) also seeds the model init with N (scripts/train.py FLEXPI_INIT_SEED): the same
# starting loss weights in every setting, so gradients can be compared between backends.
root="$PWD/runs/diagnostics/lsd_flex_timing_tvm_masked_20261210"
git rev-parse HEAD > "$root/revision_${SLURM_JOB_ID}.txt"; git status --short >> "$root/revision_${SLURM_JOB_ID}.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv
settings=("$@"); [[ ${#settings[@]} -gt 0 ]] || settings=(mb3_masked mb3_tvm mb4_masked)
index=0
for name in "${settings[@]}"; do
  extra=
  # NAME@TAG repeats a setting into its own directory (reproducibility of the gradient between launches).
  unset FLEXPI_INIT_SEED; [[ $name == *@s[0-9]* ]] && export FLEXPI_INIT_SEED=${name##*@s}
  case ${name%%@*} in
    mb2_tvm)      batch=2 accum=24 jvp=tvm ;;
    mb3_tvm)      batch=3 accum=16 jvp=tvm ;;
    mb4_tvm)      batch=4 accum=12 jvp=tvm ;;
    mb2_masked)   batch=2 accum=24 jvp=tvm_masked ;;
    mb3_masked)   batch=3 accum=16 jvp=tvm_masked ;;
    mb4_masked)   batch=4 accum=12 jvp=tvm_masked ;;
    mb3_masked_fulljoint) batch=3 accum=16 jvp=tvm_masked extra=model.flex_joint.enabled=false ;;
    mb3_tvm_fulljoint)    batch=3 accum=16 jvp=tvm extra=model.flex_joint.enabled=false ;;
    mb2_explicit) batch=2 accum=24 jvp=explicit ;;
    mb4_explicit) batch=4 accum=12 jvp=explicit ;;
    # One flex regime per microbatch: one attention mask, so the fused kernel runs batched instead of per sample.
    mb2_tvm_share) batch=2 accum=24 jvp=tvm extra=model.flex_joint.share_within_microbatch=true ;;
    mb4_tvm_share) batch=4 accum=12 jvp=tvm extra=model.flex_joint.share_within_microbatch=true ;;
    # Reference: the same recipe without flex-joint (every stream present and joint), the ~30 s/update case.
    mb2_tvm_fulljoint) batch=2 accum=24 jvp=tvm extra=model.flex_joint.enabled=false ;;
    *) echo "unknown setting $name"; continue ;;
  esac
  dir="$root/$name"; mkdir -p "$dir"
  echo "=== $name: batch_size=$batch accumulation=$accum jvp_attention=$jvp $extra ($(date -Is))"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > "$dir/gpu.csv" &
  smi=$!
  FLEXPI_STEP_TIMING_MAX_MICROSTEPS=$((3 * accum + 1)) \
  srun --ntasks=1 --kill-on-bad-exit=1 python -m accelerate.commands.launch \
    --config_file scripts/accelerate_configs/accelerate_zero2_ds.yaml \
    --num_processes 4 --num_machines 1 \
    --main_process_port "$((15000 + (SLURM_JOB_ID + index) % 30000))" \
    scripts/train.py --config-name=flowmap_robotwin_preview_lsd_bimodal_v2_streams \
    "output_dir=$dir" "hydra.run.dir=$dir" batch_size="$batch" gradient_accumulation_steps="$accum" \
    model.flow_map.jvp_attention="$jvp" wandb.enabled=false eval_every=0 eval_at_start=false eval_on_pause=false \
    save_every=0 train_video_log_every=0 $extra > "$dir/train_stdout.log" 2>&1
  echo "=== $name exit $?"
  kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null
  grep -E "Traceback|Error|out of memory|OutOfMemory" "$dir/train_stdout.log" | head -5
  for _ in $(seq 120); do
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)
    (( busy == 0 )) && break; sleep 1
  done
  index=$((index + 1))
done
python "$root/summarize.py" "$root"
