#!/bin/bash
# UNVERIFIED Lawrencium settings: set --account (and check partition, QoS and GPU type) before submitting.
# Verify the training env on an A40: driver/CUDA, fp16, compiled FlexAttention, 8-bit Adam, a train step.
#   sbatch scripts/lawrencium/gpu_check.sbatch          # then: cat logs/omol-gpucheck-<jobid>.out
#SBATCH --job-name=omol-gpucheck
#SBATCH --account=CHANGEME
#SBATCH --partition=es1
#SBATCH --qos=es_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/lawrencium/env.sh train
source scripts/common/gpu_check_job.sh
