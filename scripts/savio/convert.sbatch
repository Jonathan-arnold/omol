#!/bin/bash
# Convert raw .aselmdb splits to packed arrays. Submit from the repo root:
#   sbatch scripts/savio/convert.sbatch
#SBATCH --job-name=omol-convert
#SBATCH --account=ic_piml
#SBATCH --partition=savio3
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/savio/env.sh data
source scripts/common/convert_job.sh
