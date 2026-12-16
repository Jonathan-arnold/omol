#!/bin/bash
# Download the OMol25 4M train split and official val split.
# Run on the data transfer node (ssh dtn.brc.berkeley.edu), from the repo root, ideally in tmux/screen.
# Prereqs: accepted the gate at https://huggingface.co/facebook/OMol25 and ran `hf auth login`.
#
# The split file names are in the gated DATASET.md, so check the patterns first:
#   python -m omol.data.download --list
#   bash scripts/savio/download.sh --dry-run
set -euo pipefail
source scripts/savio/env.sh
TRAIN_PATTERN="${TRAIN_PATTERN:-*4M*}"
VAL_PATTERN="${VAL_PATTERN:-*val*}"
python -m omol.data.download --out "$OMOL_RAW" \
  --include "$TRAIN_PATTERN" --include "$VAL_PATTERN" "$@"
