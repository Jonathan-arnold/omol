#!/bin/bash
# Convert raw .aselmdb splits to packed arrays. Submit from the repo root:
#   TRAIN_SRC=<dir> VAL_SRC=<dir> sbatch --account=<fc_account> scripts/savio/convert.sbatch
#SBATCH --job-name=omol-convert
#SBATCH --account=ic_piml
#SBATCH --partition=savio3
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source scripts/savio/env.sh
: "${TRAIN_SRC:?set TRAIN_SRC to the directory of train_4M .aselmdb files}"
: "${VAL_SRC:?set VAL_SRC to the directory of val .aselmdb files}"
W="${SLURM_CPUS_PER_TASK:-32}"

python -m omol.data.convert --src "$TRAIN_SRC" --out "$OMOL_PACKED/train_4M" --workers "$W"
python -m omol.data.convert --src "$VAL_SRC"   --out "$OMOL_PACKED/val" --workers "$W" \
  --stats-from "$OMOL_PACKED/train_4M"
