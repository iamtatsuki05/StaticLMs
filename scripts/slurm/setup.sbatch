#!/usr/bin/env bash
#SBATCH --job-name=staticlm-setup
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out
# Build $STATICLM_ROOT/venv and install the checkout in $STATICLM_ROOT/code into it.
# Submit from $STATICLM_ROOT with STATICLM_ROOT and PYTHON (a Python 3.12 interpreter) exported.
set -euo pipefail
: "${STATICLM_ROOT:?export STATICLM_ROOT, the directory holding code/}"
: "${PYTHON:?export PYTHON, a Python 3.12 interpreter}"
export HF_HUB_DISABLE_TELEMETRY=1
cd "$STATICLM_ROOT"
# Plain venv + pip: compute nodes cannot always run uv.
[ -x venv/bin/python ] || "$PYTHON" -m venv venv
venv/bin/python -m pip install -q --upgrade pip
venv/bin/python -m pip install -q -e code
venv/bin/python -c "import torch, transformers, staticlm; print('torch', torch.__version__, 'transformers', transformers.__version__, 'staticlm', staticlm.__version__)"
