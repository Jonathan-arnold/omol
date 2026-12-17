#!/bin/bash
# Train on Savio A40s (default: 1 GPU). Submit from the repo root:
#   sbatch scripts/savio/train.sbatch configs/debug.yaml [--set key=value ...]
#   sbatch --gres=gpu:A40:2 --cpus-per-task=16 scripts/savio/train.sbatch configs/x.yaml   # both GPUs of a node
# The trainer checkpoints shortly before the time limit and the job resubmits itself
# to continue (set REQUEUE=0 to disable). Runs resume from <run_dir>/ckpt.
# 8 h is the ic_piml account maximum, so long runs chain several jobs.
#SBATCH --job-name=omol-train
#SBATCH --account=ic_piml
#SBATCH --partition=savio3_gpu
#SBATCH --qos=a40_gpu3_ica
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/savio/env.sh train
source scripts/common/train_job.sh
