#!/bin/bash
# Verify the training env on an A40: driver/CUDA, fp16, compiled FlexAttention, 8-bit Adam, a train step.
#   sbatch scripts/savio/gpu_check.sbatch          # then: cat logs/omol-gpucheck-<jobid>.out
#SBATCH --job-name=omol-gpucheck
#SBATCH --account=ic_piml
#SBATCH --partition=savio3_gpu
#SBATCH --qos=a40_gpu3_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/savio/env.sh train
echo "host $(hostname)"
nvidia-smi
which gcc cc 2>&1; gcc --version 2>&1 | head -1
python scripts/check_gpu.py
