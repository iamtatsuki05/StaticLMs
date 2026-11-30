#!/usr/bin/env bash
#SBATCH --job-name=staticlm-multi
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out
# Train one decoder with one process per GPU of the allocation (torchrun), then score it on the dev set.
# Request GPUs of one type on one node, for example `sbatch --gres=gpu:a6000:4 ...`. Same variables as
# train_eval.sbatch: STATICLM_ROOT, DATA_DIR, CONFIG, NAME, optional TRAIN_ARGS. Use CONFIG=config/train/distributed.yaml
# to keep 1,024 windows per step on any number of GPUs; add TRAIN_ARGS="--training.deepspeed=config/deepspeed/zero1.json
# --training.bf16=False" for DeepSpeed (needs `pip install -e 'code[distributed]'`).
set -euo pipefail
: "${STATICLM_ROOT:?}" "${DATA_DIR:?}" "${CONFIG:?}" "${NAME:?}"
export HF_HUB_DISABLE_TELEMETRY=1
OUT="$STATICLM_ROOT/outputs/$NAME"
if [ -f "$OUT/eval.json" ]; then echo "skip $NAME: $OUT/eval.json exists"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
NUM_GPUS=${SLURM_GPUS_ON_NODE:?request GPUs with --gres}
BIN="$STATICLM_ROOT/venv/bin"
cd "$STATICLM_ROOT/code"
# shellcheck disable=SC2086  # TRAIN_ARGS is a list of flags
"$BIN/torchrun" --standalone --nproc_per_node="$NUM_GPUS" scripts/train/train.py "$CONFIG" \
  --training.output_dir="$OUT" --table.path="$DATA_DIR/table.npy" --data.train_file="$DATA_DIR/train.bin" \
  ${TRAIN_ARGS:-}
"$BIN/staticlm-eval" config/eval/default.yaml \
  --model_path="$OUT/final" --eval_file="$DATA_DIR/valid.bin" --output_file="$OUT/eval.json"
