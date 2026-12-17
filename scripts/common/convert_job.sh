# Body of scripts/<cluster>/convert.sbatch, sourced after the cluster's env.sh with the data env.
# Sources default to the download dirs; override with TRAIN_SRC=... VAL_SRC=...
TRAIN_SRC="${TRAIN_SRC:-$OMOL_RAW/train_4M}"
VAL_SRC="${VAL_SRC:-$OMOL_RAW/val}"
W="${SLURM_CPUS_PER_TASK:-32}"

python -m omol.data.convert --src "$TRAIN_SRC" --out "$OMOL_PACKED/train_4M" --workers "$W"
python -m omol.data.convert --src "$VAL_SRC"   --out "$OMOL_PACKED/val" --workers "$W" \
  --stats-from "$OMOL_PACKED/train_4M"
