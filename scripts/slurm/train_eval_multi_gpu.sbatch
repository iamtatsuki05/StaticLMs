#!/usr/bin/env bash
#SBATCH --job-name=staticlm-multi
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out
# Train one decoder with one process per GPU of the allocation (torchrun), then score it on the dev set.
# Request GPUs of one type on one node, for example `sbatch --gres=gpu:a6000:4 ...`. Same variables as
# train_eval.sbatch: STATICLM_ROOT, CONFIG, NAME and EVAL_CONFIG, optional TRAIN_ARGS and EVAL_ARGS, and the same
# datasets cache (HF_DATASETS_CACHE): rank 0 tokenizes, the other ranks read its cache. Use
# CONFIG=config/train/distributed.yaml to keep 1,024 blocks per step on any number of GPUs; add
# TRAIN_ARGS="--deepspeed=config/train/ds_config/ds_zero1.json" for DeepSpeed (needs `pip install -e 'code[distributed]'`).
set -euo pipefail
: "${STATICLM_ROOT:?}" "${CONFIG:?}" "${NAME:?}"
: "${EVAL_CONFIG:?set it to the staticlm-eval config that matches the data of CONFIG (see the top of this script)}"
export HF_HUB_DISABLE_TELEMETRY=1
OUT="$STATICLM_ROOT/outputs/$NAME"
if [ -f "$OUT/eval.json" ]; then echo "skip $NAME: $OUT/eval.json exists"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
NUM_GPUS=${SLURM_GPUS_ON_NODE:?request GPUs with --gres}
BIN="$STATICLM_ROOT/venv/bin"
cd "$STATICLM_ROOT/code"
# shellcheck disable=SC2086  # TRAIN_ARGS is a list of flags
"$BIN/torchrun" --standalone --nproc_per_node="$NUM_GPUS" scripts/train/train.py "$CONFIG" \
  --output_dir="$OUT" \
  ${TRAIN_ARGS:-}
# shellcheck disable=SC2086  # EVAL_ARGS is a list of flags
"$BIN/staticlm-eval" "$EVAL_CONFIG" \
  --model_name_or_path "$OUT/final" --output_file "$OUT/eval.json" \
  ${EVAL_ARGS:-}
