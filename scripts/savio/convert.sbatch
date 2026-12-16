#!/bin/bash
# Convert raw .aselmdb splits to packed arrays. Submit from the repo root:
#   sbatch scripts/savio/convert.sbatch
# Sources default to the download dirs; override with TRAIN_SRC=... VAL_SRC=...
#SBATCH --job-name=omol-convert
#SBATCH --account=ic_piml
#SBATCH --partition=savio3
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source scripts/savio/env.sh data
TRAIN_SRC="${TRAIN_SRC:-$OMOL_RAW/train_4M}"
VAL_SRC="${VAL_SRC:-$OMOL_RAW/val}"
W="${SLURM_CPUS_PER_TASK:-32}"

python -m omol.data.convert --src "$TRAIN_SRC" --out "$OMOL_PACKED/train_4M" --workers "$W"
python -m omol.data.convert --src "$VAL_SRC"   --out "$OMOL_PACKED/val" --workers "$W" \
  --stats-from "$OMOL_PACKED/train_4M"
