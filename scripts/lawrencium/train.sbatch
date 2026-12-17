#!/bin/bash
# Train on a Lawrencium H200 (es2, low-priority QoS). Submit from the repo root:
#   sbatch scripts/lawrencium/train.sbatch configs/debug.yaml [--set key=value ...]
# Default GPU is one H200 on es2. To use an H100 instead, override the GPU request on the command line
# (add --partition=<name> if the H100s are in another partition; see: sinfo -o "%P %G" | grep -i h100):
#   sbatch --gres=gpu:H100:1 scripts/lawrencium/train.sbatch configs/2m.yaml
# H100s have 80 GB, so very large models may need a smaller data.micro_rows than on the H200 (141 GB).
# The trainer checkpoints shortly before the time limit and the job resubmits itself
# to continue (set REQUEUE=0 to disable). Runs resume from <run_dir>/ckpt.
# es_lowprio jobs can be preempted at any time. --requeue lets Slurm put a preempted job back
# in the queue; it restarts from the last checkpoint, so work since then (train.ckpt_every steps)
# is lost. Lower ckpt_every for long steps.
#SBATCH --job-name=omol-train
#SBATCH --account=lr_ninjaone
#SBATCH --partition=es2
#SBATCH --qos=es_lowprio
#SBATCH --gres=gpu:H200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/lawrencium/env.sh train
source scripts/common/train_job.sh
