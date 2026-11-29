#!/usr/bin/env bash
#SBATCH --job-name=rescan-setup
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out
# Build $RESCAN_ROOT/venv and install the checkout in $RESCAN_ROOT/code into it.
# Submit from $RESCAN_ROOT with RESCAN_ROOT and PYTHON (a Python 3.12 interpreter) exported.
set -euo pipefail
: "${RESCAN_ROOT:?export RESCAN_ROOT, the directory holding code/}"
: "${PYTHON:?export PYTHON, a Python 3.12 interpreter}"
export HF_HUB_DISABLE_TELEMETRY=1
cd "$RESCAN_ROOT"
# Plain venv + pip: compute nodes cannot always run uv.
[ -x venv/bin/python ] || "$PYTHON" -m venv venv
venv/bin/python -m pip install -q --upgrade pip
venv/bin/python -m pip install -q -e code
venv/bin/python -c "import torch, transformers, rescan; print('torch', torch.__version__, 'transformers', transformers.__version__, 'rescan', rescan.__version__)"
