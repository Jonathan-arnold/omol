#!/bin/bash
# UNVERIFIED Lawrencium settings: set --account (and check partition, QoS and GPU type) before submitting.
# Train on Lawrencium A40s (default: 1 GPU). Submit from the repo root:
#   sbatch scripts/lawrencium/train.sbatch configs/debug.yaml [--set key=value ...]
#   sbatch --gres=gpu:A40:2 --cpus-per-task=16 scripts/lawrencium/train.sbatch configs/x.yaml   # both GPUs of a node
# The trainer checkpoints shortly before the time limit and the job resubmits itself
# to continue (set REQUEUE=0 to disable). Runs resume from <run_dir>/ckpt.
#SBATCH --job-name=omol-train
#SBATCH --account=CHANGEME
#SBATCH --partition=es1
#SBATCH --qos=es_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/lawrencium/env.sh train
source scripts/common/train_job.sh
