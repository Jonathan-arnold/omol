#!/bin/bash
# One-time: create the Python env in scratch and install this repo + data deps.
# Run from the repo root on a login node:  bash scripts/savio/setup_env.sh
set -euo pipefail
source scripts/savio/env.sh
mkdir -p "$OMOL_SCRATCH"
if [ ! -d "$OMOL_ENV" ]; then
  conda create -y -p "$OMOL_ENV" python=3.11
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$OMOL_ENV"
pip install -e '.[data,dev]'
python -c "import fairchem.core, huggingface_hub; print('ok')"
