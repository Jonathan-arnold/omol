#!/bin/bash
# Download + extract the OMol25 4M train split and official val split (~39 GB of archives).
# Run on the data transfer node (ssh dtn.brc.berkeley.edu), from the repo root, inside tmux.
# Safe to rerun: downloads resume and finished steps are skipped.
#   bash scripts/savio/download.sh --dry-run
#   bash scripts/savio/download.sh
set -euo pipefail
source scripts/savio/env.sh data
python -m omol.data.download --out "$OMOL_RAW" "$@"
