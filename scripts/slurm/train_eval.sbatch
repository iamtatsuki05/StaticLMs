#!/usr/bin/env bash
#SBATCH --job-name=staticlm
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out
# Train one decoder, then score it on the dev set. A run whose eval.json exists is skipped.
# Submit from $STATICLM_ROOT. Required: STATICLM_ROOT, CONFIG (relative to code/), NAME (output subdirectory).
# Optional: EVAL_CONFIG (default config/eval/default.yaml), TRAIN_ARGS and EVAL_ARGS, extra flags such as
# "--config_overrides conditioning=raw --max_steps 100", or "--train_file /path/to/train.parquet" with a config that
# reads files (a config with dataset_name rejects data files).
# The data comes from the configs: a datasets name or text files. The tokenized blocks are cached in
# HF_DATASETS_CACHE (default ~/.cache/huggingface/datasets); export it to a node-local or scratch disk, not a
# shared one. On a node without internet, export HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1 and either point
# HF_DATASETS_CACHE at a cache that already holds the dataset or pass local files (docs/training.md).
set -euo pipefail
: "${STATICLM_ROOT:?}" "${CONFIG:?}" "${NAME:?}"
export HF_HUB_DISABLE_TELEMETRY=1
OUT="$STATICLM_ROOT/outputs/$NAME"
if [ -f "$OUT/eval.json" ]; then echo "skip $NAME: $OUT/eval.json exists"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BIN="$STATICLM_ROOT/venv/bin"
cd "$STATICLM_ROOT/code"
# shellcheck disable=SC2086  # TRAIN_ARGS is a list of flags
"$BIN/staticlm-train" "$CONFIG" \
  --output_dir="$OUT" \
  ${TRAIN_ARGS:-}
# shellcheck disable=SC2086  # EVAL_ARGS is a list of flags
"$BIN/staticlm-eval" "${EVAL_CONFIG:-config/eval/default.yaml}" \
  --model_name_or_path "$OUT/final" --output_file "$OUT/eval.json" \
  ${EVAL_ARGS:-}
