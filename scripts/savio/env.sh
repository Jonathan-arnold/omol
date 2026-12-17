# Savio settings. From the repo root:  source scripts/savio/env.sh data|train
export OMOL_CLUSTER=savio
export OMOL_SCRATCH="${OMOL_SCRATCH:-/global/scratch/users/$USER/omol}"
export OMOL_GPU_TYPE="${OMOL_GPU_TYPE:-A40}"               # used when train.sbatch resubmits itself
export OMOL_CONDA_MODULE="${OMOL_CONDA_MODULE:-anaconda3}"
source scripts/common/env.sh "$@"
