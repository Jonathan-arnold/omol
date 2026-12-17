# Lawrencium settings. From the repo root:  source scripts/lawrencium/env.sh data|train
export OMOL_CLUSTER=lawrencium
# Scratch root (envs, data, runs, caches): defaults to the directory containing the repo clone.
export OMOL_SCRATCH="${OMOL_SCRATCH:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export OMOL_GPU_TYPE="${OMOL_GPU_TYPE:-H200}"               # fallback GPU type if a resubmitting job can't read its own request
# Lawrencium has no anaconda3 module; the setup scripts install Miniforge into $OMOL_SCRATCH instead.
export OMOL_CONDA_MODULE="${OMOL_CONDA_MODULE:-}"
source scripts/common/env.sh "$@"
