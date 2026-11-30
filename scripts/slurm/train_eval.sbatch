#!/usr/bin/env bash
#SBATCH --job-name=staticlm
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out
# Train one decoder, then score it on the dev set. A run whose eval.json exists is skipped.
# Submit from $STATICLM_ROOT. Required: STATICLM_ROOT, DATA_DIR (table.npy, train.bin, valid.bin),
# CONFIG (relative to code/), NAME (output subdirectory). Optional: TRAIN_ARGS, extra overrides
# such as "--model.conditioning=raw --training.max_steps=100".
set -euo pipefail
: "${STATICLM_ROOT:?}" "${DATA_DIR:?}" "${CONFIG:?}" "${NAME:?}"
export HF_HUB_DISABLE_TELEMETRY=1
OUT="$STATICLM_ROOT/outputs/$NAME"
if [ -f "$OUT/eval.json" ]; then echo "skip $NAME: $OUT/eval.json exists"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BIN="$STATICLM_ROOT/venv/bin"
cd "$STATICLM_ROOT/code"
# shellcheck disable=SC2086  # TRAIN_ARGS is a list of flags
"$BIN/staticlm-train" "$CONFIG" \
  --training.output_dir="$OUT" --table.path="$DATA_DIR/table.npy" --data.train_file="$DATA_DIR/train.bin" \
  ${TRAIN_ARGS:-}
"$BIN/staticlm-eval" config/eval/default.yaml \
  --model_path="$OUT/final" --eval_file="$DATA_DIR/valid.bin" --output_file="$OUT/eval.json"
