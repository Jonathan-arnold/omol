# Sourced by the setup/download scripts: takes the cluster name as $1 and checks it.
OMOL_CLUSTER_ARG="${1:-}"
if [ -z "$OMOL_CLUSTER_ARG" ] || [ ! -f "scripts/$OMOL_CLUSTER_ARG/env.sh" ]; then
  echo "usage: bash $0 <cluster> ...   where <cluster> is one of: $(cd scripts && ls -d */ | tr -d / | grep -v common | tr '\n' ' ')" >&2
  echo "(run from the repo root)" >&2
  exit 2
fi
