#!/bin/bash
# Train on Savio A40s (default: 1 GPU). Submit from the repo root:
#   sbatch scripts/savio/train.sbatch configs/debug.yaml [--set key=value ...]
#   sbatch --gres=gpu:A40:2 --cpus-per-task=16 scripts/savio/train.sbatch configs/x.yaml   # both GPUs of a node
# The trainer checkpoints shortly before the time limit and this script resubmits
# itself to continue (set REQUEUE=0 to disable). Runs resume from <run_dir>/ckpt.
# 8 h is the ic_piml account maximum, so long runs chain several jobs.
#SBATCH --job-name=omol-train
#SBATCH --account=ic_piml
#SBATCH --partition=savio3_gpu
#SBATCH --qos=a40_gpu3_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/savio/env.sh train

# Leave MARGIN seconds before the time limit to write the checkpoint (raise for very large models).
END=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
export OMOL_DEADLINE=$(( $(date -d "$END" +%s) - ${MARGIN:-900} ))
NGPU=$(nvidia-smi -L | wc -l)
echo "job $SLURM_JOB_ID on $(hostname): $NGPU GPU(s), deadline $(date -d @$OMOL_DEADLINE)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

torchrun --standalone --nproc_per_node="$NGPU" -m omol.train "$@"
code=$?
if [ "$code" -eq 3 ] && [ "${REQUEUE:-1}" = 1 ]; then
  echo "time limit reached; resubmitting"
  sbatch --gres="gpu:A40:$NGPU" --cpus-per-task="$SLURM_CPUS_PER_TASK" --time="$(squeue -h -j "$SLURM_JOB_ID" -o %l)" \
    scripts/savio/train.sbatch "$@"
  exit 0
fi
exit "$code"
