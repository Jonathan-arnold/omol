#!/bin/bash
# One-time: create the data env in scratch and install this repo + data deps (fairchem, CPU).
# Run from the repo root on a login node:  bash scripts/common/setup_env.sh savio|lawrencium
set -euo pipefail
source scripts/common/cluster.sh
source "scripts/$OMOL_CLUSTER_ARG/env.sh" data
module load "$OMOL_CONDA_MODULE"
mkdir -p "$OMOL_SCRATCH"
if [ ! -x "$OMOL_ENV/bin/python" ]; then
  conda create -y -p "$OMOL_ENV" python=3.11
fi
PY="$OMOL_ENV/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -e '.[data,dev]'
"$PY" - <<'PYEOF'
import os, sys, fairchem.core, omol, torch
from fairchem.core.datasets import AseDBDataset
assert sys.prefix.startswith(os.environ["OMOL_ENV"]), sys.prefix
for m in (torch, fairchem.core):
    assert m.__file__.startswith(sys.prefix), f"{m.__name__} loaded from {m.__file__}, not the env"
# omol is an editable install, so it should load from this repo's src/.
assert omol.__file__.startswith(os.path.abspath("src")), f"omol loaded from {omol.__file__}"
print("ok:", sys.prefix, "torch", torch.__version__)
PYEOF
