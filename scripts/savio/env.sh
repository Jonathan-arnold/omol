# Savio settings. From the repo root:  source scripts/savio/env.sh data|train
export OMOL_CLUSTER=savio
# Scratch root (envs, data, runs, caches): defaults to the directory containing the repo clone.
export OMOL_SCRATCH="${OMOL_SCRATCH:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export OMOL_GPU_TYPE="${OMOL_GPU_TYPE:-A40}"               # fallback GPU type if a resubmitting job can't read its own request
export OMOL_CONDA_MODULE="${OMOL_CONDA_MODULE:-anaconda3}"
source scripts/common/env.sh "$@"
