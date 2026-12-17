# Sourced by the setup/download scripts: takes the cluster name as $1 and checks it.
OMOL_CLUSTER_ARG="${1:-}"
if [ -z "$OMOL_CLUSTER_ARG" ] || [ ! -f "scripts/$OMOL_CLUSTER_ARG/env.sh" ]; then
  echo "usage: bash $0 <cluster> ...   where <cluster> is one of: $(cd scripts && ls -d */ | tr -d / | grep -v common | tr '\n' ' ')" >&2
  echo "(run from the repo root)" >&2
  exit 2
fi

# Make `conda` available. Uses the cluster's module (OMOL_CONDA_MODULE) if set and loadable;
# otherwise installs Miniforge once into $OMOL_SCRATCH/miniforge3 (no module system needed).
load_conda() {
  if [ -n "${OMOL_CONDA_MODULE:-}" ] && module load "$OMOL_CONDA_MODULE" 2>/dev/null \
     && command -v conda >/dev/null; then
    return
  fi
  local mf="$OMOL_SCRATCH/miniforge3"
  if [ ! -x "$mf/bin/conda" ]; then
    echo "no conda module; installing Miniforge into $mf"
    local inst="$OMOL_SCRATCH/miniforge-installer.sh"
    mkdir -p "$OMOL_SCRATCH"
    curl -fsSL -o "$inst" \
      "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
    bash "$inst" -b -p "$mf"
    rm -f "$inst"
  fi
  export PATH="$mf/bin:$PATH"
}
