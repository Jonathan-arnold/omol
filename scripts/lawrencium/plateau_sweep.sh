#!/bin/bash
# Submit the zero-force plateau sweep: 4 sizes x 3 seeds, one single-H100 job per run. From the repo root:
#   DRY_RUN=1 bash scripts/lawrencium/plateau_sweep.sh      # print the jobs without submitting
#   bash scripts/lawrencium/plateau_sweep.sh                # extra arguments go to sbatch, e.g. --gres=gpu:H200:1
# NEIGHBOR=1 adds each atom's nearest neighbor to its token (model.neighbor); run names get an -nn suffix.
# Override with SIZES="256x4 384x6" SEEDS="3 4" LR=3e-3. Finished and queued runs are skipped, so it is
# safe to rerun. The seed sets both the initialization and the data order (shared across sizes).
set -euo pipefail
SIZES="${SIZES:-192x3 256x4 384x6 512x8}"  # width x layers: 1.3M 3.2M 10.6M 25.7M params
SEEDS="${SEEDS:-0 1 2}"
LR="${LR:-1e-3}"
tag=""; [ "${NEIGHBOR:-0}" = 1 ] && tag="-nn"
scratch="${OMOL_SCRATCH:-$(cd .. && pwd)}"  # same default as scripts/lawrencium/env.sh
queued=""
[ "${DRY_RUN:-0}" = 1 ] || queued=$(squeue -h -u "$USER" -o %j)

for seed in $SEEDS; do
  for size in $SIZES; do
    name="plateau-$size-lr$LR$tag-s$seed"
    run="$scratch/runs/plateau/$size-lr$LR$tag-s$seed"
    if [ -e "$run/DONE" ]; then echo "done, skipping:   $name"; continue; fi
    if grep -qxF "$name" <<<"$queued"; then echo "queued, skipping: $name"; continue; fi
    cmd=(sbatch --job-name="$name" --time=1:00:00 --gres=gpu:H100:1 "$@" scripts/lawrencium/train.sbatch configs/plateau.yaml
      --set "model.d_model=${size%x*}" --set "model.n_layers=${size#*x}" --set "optim.lr=$LR"
      --set "train.seed=$seed" --set "train.run_dir=$run")
    [ -z "$tag" ] || cmd+=(--set model.neighbor=true)
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
  done
done
