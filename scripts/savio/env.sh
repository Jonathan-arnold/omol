# Shared settings for Savio. Source this: `source scripts/savio/env.sh`
# Override any of these by exporting them before sourcing.
export OMOL_SCRATCH="${OMOL_SCRATCH:-/global/scratch/users/$USER/omol}"
export OMOL_ENV="${OMOL_ENV:-$OMOL_SCRATCH/env}"          # conda env (too big for $HOME quota)
export OMOL_RAW="${OMOL_RAW:-$OMOL_SCRATCH/data/raw}"      # downloaded .aselmdb files
export OMOL_PACKED="${OMOL_PACKED:-$OMOL_SCRATCH/data/packed}"
export HF_HOME="${HF_HOME:-$OMOL_SCRATCH/hf_cache}"       # keep HF cache off $HOME
export PYTHONNOUSERSITE=1                                  # never pick up packages from ~/.local

# Put the env first on PATH directly instead of relying on `conda activate`,
# which does not work reliably in non-interactive shells (sbatch, bash script.sh).
if [ -x "$OMOL_ENV/bin/python" ]; then
  export PATH="$OMOL_ENV/bin:$PATH"
  export CONDA_PREFIX="$OMOL_ENV"
fi
