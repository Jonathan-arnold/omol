# Shared settings for Savio. Source this: `source scripts/savio/env.sh`
# Override any of these by exporting them before sourcing.
export OMOL_SCRATCH="${OMOL_SCRATCH:-/global/scratch/users/$USER/omol}"
export OMOL_ENV="${OMOL_ENV:-$OMOL_SCRATCH/env}"          # conda env (too big for $HOME quota)
export OMOL_RAW="${OMOL_RAW:-$OMOL_SCRATCH/data/raw}"      # downloaded .aselmdb files
export OMOL_PACKED="${OMOL_PACKED:-$OMOL_SCRATCH/data/packed}"
export HF_HOME="${HF_HOME:-$OMOL_SCRATCH/hf_cache}"       # keep HF cache off $HOME

module load anaconda3 2>/dev/null || true
if [ -d "$OMOL_ENV" ]; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$OMOL_ENV"
fi
