#!/bin/bash
# UNVERIFIED Lawrencium settings: set --account (and check partition, QoS and GPU type) before submitting.
# Convert raw .aselmdb splits to packed arrays. Submit from the repo root:
#   sbatch scripts/lawrencium/convert.sbatch
#SBATCH --job-name=omol-convert
#SBATCH --account=CHANGEME
#SBATCH --partition=lr7
#SBATCH --qos=lr_normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/lawrencium/env.sh data
source scripts/common/convert_job.sh
