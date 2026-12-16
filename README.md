# omol

Parameter-count scaling study of a plain transformer on the [OMol25](https://huggingface.co/facebook/OMol25) dataset. Experiments run on Berkeley's Savio cluster.

## Data

We use the OMol25 **4M training subset** (3,986,754 structures) and the **official validation split**.
The model is direct-force only: we store no energies.

Raw `.aselmdb` files are converted once into packed, memory-mappable NumPy arrays
(`src/omol/data/convert.py`). Molecule `i` is atoms `offsets[i]:offsets[i+1]`:

| file | dtype | shape |
|---|---|---|
| `atomic_numbers.npy` | uint8 | `[N_atoms]` |
| `positions.npy` | float32 | `[N_atoms, 3]` (Å) |
| `forces.npy` | float32 | `[N_atoms, 3]` (eV/Å) |
| `offsets.npy` | int64 | `[N_mols + 1]` |
| `charge.npy`, `spin.npy` | int8 | `[N_mols]` |
| `meta.json` | | counts, force RMS (from train), element/charge/spin histograms |

The data stays in host memory (mmap / page cache); only batches go to the GPU.
Read it with `omol.data.packed.PackedSplit`.

### On Savio

```bash
git clone https://github.com/Jonathan-arnold/omol.git && cd omol
bash scripts/savio/setup_env.sh                 # once: conda env in scratch

# 1. Download (on the DTN: ssh dtn.brc.berkeley.edu). Needs the HF gate accepted + `hf auth login`.
source scripts/savio/env.sh
python -m omol.data.download --list             # find the 4M / val file names
bash scripts/savio/download.sh --dry-run        # check patterns (override TRAIN_PATTERN / VAL_PATTERN)
bash scripts/savio/download.sh

# 2. Convert (compute node)
TRAIN_SRC=$OMOL_RAW/<train dir> VAL_SRC=$OMOL_RAW/<val dir> \
  sbatch --account=<fc_account> scripts/savio/convert.sbatch
```

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/pytest
```
