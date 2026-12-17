#!/bin/bash
# Verify the training env on an H200: driver/CUDA, fp16, compiled FlexAttention, 8-bit Adam, a train step.
#   sbatch scripts/lawrencium/gpu_check.sbatch          # then: cat logs/omol-gpucheck-<jobid>.out
#SBATCH --job-name=omol-gpucheck
#SBATCH --account=lr_ninjaone
#SBATCH --partition=es2
#SBATCH --qos=es_lowprio
#SBATCH --gres=gpu:H200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/lawrencium/env.sh train
source scripts/common/gpu_check_job.sh
