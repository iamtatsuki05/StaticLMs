#!/usr/bin/env bash
#SBATCH --job-name=staticlm
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out
# Train one decoder, then score it on the dev set. A run whose eval.json exists is skipped.
# Submit from $STATICLM_ROOT. Required: STATICLM_ROOT, DATA_DIR (train.bin, valid.bin),
# CONFIG (relative to code/), NAME (output subdirectory). Optional: TRAIN_ARGS, extra overrides
# such as "--config_overrides conditioning=raw --max_steps 100".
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
  --output_dir="$OUT" --train_file="$DATA_DIR/train.bin" \
  ${TRAIN_ARGS:-}
"$BIN/staticlm-eval" config/eval/default.yaml \
  --model_name_or_path "$OUT/final" --validation_file "$DATA_DIR/valid.bin" --output_file "$OUT/eval.json"
