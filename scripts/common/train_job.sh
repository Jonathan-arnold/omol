# Body of scripts/<cluster>/train.sbatch, sourced after the cluster's env.sh (OMOL_CLUSTER set).
# Leave MARGIN seconds before the time limit to write the checkpoint (raise for very large models).
END=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
export OMOL_DEADLINE=$(( $(date -d "$END" +%s) - ${MARGIN:-900} ))
NGPU=$(nvidia-smi -L | wc -l)
echo "job $SLURM_JOB_ID on $(hostname) ($OMOL_CLUSTER): $NGPU GPU(s), deadline $(date -d @$OMOL_DEADLINE)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# Stage the packed data into node-local RAM (/dev/shm). Training reads random molecules, and small
# random reads from the parallel scratch filesystem are far too slow to feed the GPU. ~11 GB for
# train_4M + val; it counts toward the job's memory. OMOL_STAGE=0 reads from scratch directly.
if [ "${OMOL_STAGE:-1}" = 1 ]; then
  STAGE="${OMOL_STAGE_DIR:-/dev/shm}/omol-$SLURM_JOB_ID"
  cleanup_stage() { rm -rf "$STAGE"; }
  trap cleanup_stage EXIT
  trap 'cleanup_stage; exit 143' TERM INT
  t0=$(date +%s)
  for split in train_4M val; do
    mkdir -p "$STAGE/$split"
    cp "$OMOL_PACKED/$split"/*.npy "$OMOL_PACKED/$split/meta.json" "$STAGE/$split/"
  done
  echo "staged $(du -sh "$STAGE" | cut -f1) of packed data to $STAGE in $(( $(date +%s) - t0 )) s"
  export OMOL_PACKED="$STAGE"
fi

torchrun --standalone --nproc_per_node="$NGPU" -m omol.train "$@" &
wait $!
code=$?
if [ "$code" -eq 3 ] && [ "${REQUEUE:-1}" = 1 ]; then
  echo "time limit reached; resubmitting"
  # Resubmit with this job's own partition, QoS and GPU request, so command-line overrides
  # (e.g. --gres=gpu:H100:1 --partition=...) carry through the whole chain of jobs.
  GRES=$(squeue -h -j "$SLURM_JOB_ID" -o %b | sed -E 's#^gres[/:]##')
  [ -n "$GRES" ] && [ "$GRES" != "N/A" ] || GRES="gpu:$OMOL_GPU_TYPE:$NGPU"
  sbatch --gres="$GRES" --partition="$SLURM_JOB_PARTITION" --qos="$(squeue -h -j "$SLURM_JOB_ID" -o %q)" \
    --cpus-per-task="$SLURM_CPUS_PER_TASK" --time="$(squeue -h -j "$SLURM_JOB_ID" -o %l)" \
    "scripts/$OMOL_CLUSTER/train.sbatch" "$@"
  exit 0
fi
exit "$code"
