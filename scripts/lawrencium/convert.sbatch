#!/bin/bash
# Convert raw .aselmdb splits to packed arrays. Submit from the repo root:
#   sbatch scripts/lawrencium/convert.sbatch
# Low-priority QoS: if preempted, Slurm requeues it and conversion resumes from finished chunks.
#SBATCH --job-name=omol-convert
#SBATCH --account=lr_ninjaone
#SBATCH --partition=lr4
#SBATCH --qos=lr_lowprio
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/lawrencium/env.sh data
source scripts/common/convert_job.sh
