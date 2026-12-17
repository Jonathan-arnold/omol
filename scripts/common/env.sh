# Settings shared by every cluster. Do not source this directly; source the cluster's file,
# which sets the cluster defaults and then sources this one. From the repo root:
#   source scripts/savio/env.sh data         # data env (fairchem; download + conversion, CPU)
#   source scripts/lawrencium/env.sh train   # training env (torch built for the GPU driver; no fairchem)
# Override any of these by exporting them before sourcing.
: "${OMOL_CLUSTER:?source scripts/<cluster>/env.sh, not scripts/common/env.sh}"
export OMOL_SCRATCH="${OMOL_SCRATCH:-/global/scratch/users/$USER/omol}"
export OMOL_DATA_ENV="${OMOL_DATA_ENV:-$OMOL_SCRATCH/env}"
export OMOL_TRAIN_ENV="${OMOL_TRAIN_ENV:-$OMOL_SCRATCH/env-train}"
export OMOL_RAW="${OMOL_RAW:-$OMOL_SCRATCH/data/raw}"      # downloaded .aselmdb files
export OMOL_PACKED="${OMOL_PACKED:-$OMOL_SCRATCH/data/packed}"
export HF_HOME="${HF_HOME:-$OMOL_SCRATCH/hf_cache}"
# torch.compile / Triton caches default to $HOME, which has a small quota.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$OMOL_SCRATCH/cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$OMOL_SCRATCH/cache/inductor}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$OMOL_SCRATCH/cache/pip}"
# Pin Triton's floating-point fusion (its default changes in Triton 3.10) so kernel numerics stay fixed.
export TRITON_DEFAULT_FP_FUSION="${TRITON_DEFAULT_FP_FUSION:-1}"
export PYTHONNOUSERSITE=1                                  # never pick up packages from ~/.local

# Callers must pass data or train explicitly: a sourced file with no arguments inherits the caller's.
case "${1:-}" in
  train) export OMOL_ENV="$OMOL_TRAIN_ENV" ;;
  data)  export OMOL_ENV="$OMOL_DATA_ENV" ;;
  *) echo "env.sh: pass 'data' or 'train' (got '${1:-}')" >&2; return 1 ;;
esac
# Put the env first on PATH directly instead of relying on `conda activate`,
# which does not work reliably in non-interactive shells (sbatch, bash script.sh).
if [ -x "$OMOL_ENV/bin/python" ]; then
  export PATH="$OMOL_ENV/bin:$PATH"
  export CONDA_PREFIX="$OMOL_ENV"
else
  echo "env.sh: no env at $OMOL_ENV yet (run the matching setup script)" >&2
fi
