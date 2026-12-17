# Body of scripts/<cluster>/train.sbatch, sourced after the cluster's env.sh (OMOL_CLUSTER, OMOL_GPU_TYPE set).
# Leave MARGIN seconds before the time limit to write the checkpoint (raise for very large models).
END=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
export OMOL_DEADLINE=$(( $(date -d "$END" +%s) - ${MARGIN:-900} ))
NGPU=$(nvidia-smi -L | wc -l)
echo "job $SLURM_JOB_ID on $(hostname) ($OMOL_CLUSTER): $NGPU GPU(s), deadline $(date -d @$OMOL_DEADLINE)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

torchrun --standalone --nproc_per_node="$NGPU" -m omol.train "$@"
code=$?
if [ "$code" -eq 3 ] && [ "${REQUEUE:-1}" = 1 ]; then
  echo "time limit reached; resubmitting"
  sbatch --gres="gpu:$OMOL_GPU_TYPE:$NGPU" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --time="$(squeue -h -j "$SLURM_JOB_ID" -o %l)" "scripts/$OMOL_CLUSTER/train.sbatch" "$@"
  exit 0
fi
exit "$code"
