# Sourced by the setup/download scripts: takes the cluster name as $1 and checks it.
OMOL_CLUSTER_ARG="${1:-}"
if [ -z "$OMOL_CLUSTER_ARG" ] || [ ! -f "scripts/$OMOL_CLUSTER_ARG/env.sh" ]; then
  echo "usage: bash $0 <cluster> ...   where <cluster> is one of: $(cd scripts && ls -d */ | tr -d / | grep -v common | tr '\n' ' ')" >&2
  echo "(run from the repo root)" >&2
  exit 2
fi

# Load conda via the module system. Data transfer nodes (dtn, lrc-xfer) have no modules:
# run the setup scripts on a login node instead.
load_conda() {
  if ! module load "$OMOL_CONDA_MODULE" 2>/dev/null || ! command -v conda >/dev/null; then
    echo "could not 'module load $OMOL_CONDA_MODULE' on $(hostname)." >&2
    echo "Run the setup scripts on a login node, not a data transfer node (dtn / lrc-xfer)." >&2
    exit 1
  fi
}
