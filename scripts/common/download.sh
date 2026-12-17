#!/bin/bash
# Download + extract the OMol25 4M train split and official val split (~39 GB of archives).
# Run on the cluster's data transfer node, from the repo root, inside tmux:
#   Savio: ssh dtn.brc.berkeley.edu
# Safe to rerun: downloads resume and finished steps are skipped.
#   bash scripts/common/download.sh savio --dry-run
#   bash scripts/common/download.sh savio
set -euo pipefail
source scripts/common/cluster.sh
shift
source "scripts/$OMOL_CLUSTER_ARG/env.sh" data
python -m omol.data.download --out "$OMOL_RAW" "$@"
