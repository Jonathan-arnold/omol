#!/bin/bash
# Create the training env: torch + torchao from the PyTorch index for a chosen CUDA build.
# Pick CUDA_TAG from the GPU nodes' driver (nvidia-smi "CUDA Version" is the newest it supports):
#   driver CUDA 13.x -> cu130 or newer ; 12.8+ -> cu128 ; 12.6+ -> cu126
#   then verify with: sbatch scripts/<cluster>/gpu_check.sbatch
# Verified on Savio 2026-12-16 (driver 580.196.11, CUDA 13.0): torch 2.15.0+cu132, torchao 0.18.0, all checks pass:
#   CUDA_TAG=cu132 TORCH_VERSION=2.15.0 TORCHAO_VERSION=0.18.0 bash scripts/common/setup_train_env.sh savio
# Run from the repo root on a login node. Set FRESH=1 to delete and rebuild an existing env.
# Writes scripts/<cluster>/train-env.lock.txt; commit it to record the working env.
set -euo pipefail
source scripts/common/cluster.sh
: "${CUDA_TAG:?set CUDA_TAG (e.g. cu132) to match the GPU driver; see header}"
source "scripts/$OMOL_CLUSTER_ARG/env.sh" train || true
module load "$OMOL_CONDA_MODULE"
INDEX="https://download.pytorch.org/whl/$CUDA_TAG"

if [ "${FRESH:-0}" = 1 ] && [ -d "$OMOL_TRAIN_ENV" ]; then
  rm -rf "$OMOL_TRAIN_ENV"
fi
if [ ! -x "$OMOL_TRAIN_ENV/bin/python" ]; then
  conda create -y -p "$OMOL_TRAIN_ENV" python=3.11
fi
PY="$OMOL_TRAIN_ENV/bin/python"
"$PY" -m pip install --upgrade pip
# torch and torchao only from the chosen CUDA index (it mirrors their dependencies). Adding PyPI as an
# extra index would let pip pick a newer torch built for a different CUDA version.
"$PY" -m pip install "torch${TORCH_VERSION:+==$TORCH_VERSION}" "torchao${TORCHAO_VERSION:+==$TORCHAO_VERSION}" --index-url "$INDEX"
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
LOCK="scripts/$OMOL_CLUSTER_ARG/train-env.lock.txt"
"$PY" -m pip freeze --exclude-editable > "$LOCK"
echo "wrote $LOCK (commit it to record the working env)"
echo "next: sbatch scripts/$OMOL_CLUSTER_ARG/gpu_check.sbatch"
