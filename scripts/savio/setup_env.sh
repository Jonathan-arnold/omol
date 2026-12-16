#!/bin/bash
# One-time: create the Python env in scratch and install this repo + data deps.
# Run from the repo root on a login node:  bash scripts/savio/setup_env.sh
set -euo pipefail
source scripts/savio/env.sh
module load anaconda3
mkdir -p "$OMOL_SCRATCH"
if [ ! -x "$OMOL_ENV/bin/python" ]; then
  conda create -y -p "$OMOL_ENV" python=3.11
fi
PY="$OMOL_ENV/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -e '.[data,dev,train]'
"$PY" - <<'PYEOF'
import sys, fairchem.core, omol, torch
from fairchem.core.datasets import AseDBDataset
assert sys.prefix.startswith(__import__("os").environ["OMOL_ENV"]), sys.prefix
import os
for m in (torch, fairchem.core):
    assert m.__file__.startswith(sys.prefix), f"{m.__name__} loaded from {m.__file__}, not the env"
# omol is an editable install, so it should load from this repo's src/.
assert omol.__file__.startswith(os.path.abspath("src")), f"omol loaded from {omol.__file__}"
print("ok:", sys.prefix, "torch", torch.__version__)
PYEOF
