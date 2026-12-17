# Lawrencium settings. From the repo root:  source scripts/lawrencium/env.sh data|train
export OMOL_CLUSTER=lawrencium
# Scratch root (envs, data, runs, caches): defaults to the directory containing the repo clone.
export OMOL_SCRATCH="${OMOL_SCRATCH:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export OMOL_GPU_TYPE="${OMOL_GPU_TYPE:-H200}"               # used when train.sbatch resubmits itself
export OMOL_CONDA_MODULE="${OMOL_CONDA_MODULE:-anaconda3}"
source scripts/common/env.sh "$@"
