#!/bin/bash
# Create the training env: torch + torchao from the PyTorch index for a chosen CUDA build.
# Pick CUDA_TAG from the A40 nodes' driver (nvidia-smi "CUDA Version" is the newest it supports):
#   driver CUDA 13.x -> cu130 ; 12.8+ -> cu128 ; 12.6+ -> cu126 ; older 12.x -> cu126 usually still works
#   (CUDA minor-version compatibility), but verify with scripts/savio/gpu_check.sbatch.
# Run from the repo root on a login node:
#   CUDA_TAG=cu126 bash scripts/savio/setup_train_env.sh
#   CUDA_TAG=cu126 TORCH_VERSION=2.8.0 bash scripts/savio/setup_train_env.sh   # pin a torch version
# Set FRESH=1 to delete and rebuild an existing env.
set -euo pipefail
: "${CUDA_TAG:?set CUDA_TAG (e.g. cu126) to match the GPU driver; see header}"
source scripts/savio/env.sh train || true
module load anaconda3
INDEX="https://download.pytorch.org/whl/$CUDA_TAG"

if [ "${FRESH:-0}" = 1 ] && [ -d "$OMOL_TRAIN_ENV" ]; then
  rm -rf "$OMOL_TRAIN_ENV"
fi
if [ ! -x "$OMOL_TRAIN_ENV/bin/python" ]; then
  conda create -y -p "$OMOL_TRAIN_ENV" python=3.11
fi
PY="$OMOL_TRAIN_ENV/bin/python"
"$PY" -m pip install --upgrade pip
# torch and torchao from the same CUDA index so their builds match.
"$PY" -m pip install "torch${TORCH_VERSION:+==$TORCH_VERSION}" torchao --index-url "$INDEX" --extra-index-url https://pypi.org/simple
# Everything else; torch/torchao are already satisfied, so pip leaves them alone.
"$PY" -m pip install -e '.[train,dev]'
"$PY" - <<'PYEOF'
import sys, torch, torchao, omol
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda build", torch.version.cuda, "| torchao", torchao.__version__)
assert torch.version.cuda, "CPU-only torch was installed"
try:
    import fairchem  # noqa: F401
    print("WARNING: fairchem is in the training env; it should not be needed here")
except ImportError:
    pass
PYEOF
echo "next: sbatch scripts/savio/gpu_check.sbatch"
