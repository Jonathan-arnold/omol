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
bash scripts/savio/setup_env.sh                 # once: data env (fairchem, CPU) in scratch
CUDA_TAG=cu132 TORCH_VERSION=2.15.0 TORCHAO_VERSION=0.18.0 bash scripts/savio/setup_train_env.sh  # once: training env (verified on A40s)
sbatch scripts/savio/gpu_check.sbatch           # verify the training env on an A40

# 1. Download (~39 GB, on the DTN: ssh dtn.brc.berkeley.edu, inside tmux). Public URLs, no login.
source scripts/savio/env.sh data
bash scripts/savio/download.sh --dry-run
bash scripts/savio/download.sh                  # -> $OMOL_RAW/{train_4M,val}

# 2. Convert (compute node)
sbatch scripts/savio/convert.sbatch            # reads $OMOL_RAW/{train_4M,val}, writes $OMOL_PACKED
```

## Training

```bash
# On Savio (1 A40 by default, 8 h jobs; checkpoints and resubmits itself at the time limit)
sbatch scripts/savio/train.sbatch configs/debug.yaml
sbatch --gres=gpu:A40:2 --cpus-per-task=16 scripts/savio/train.sbatch configs/debug.yaml --set train.parallel=fsdp --set train.run_dir='${OMOL_SCRATCH}/runs/debug-fsdp'
```

Configs are YAML (`src/omol/config.py` lists every field) with `--set key=value` overrides.
Batch size is `data.batch_rows` (rows of 512 atom slots per optimizer step); `data.micro_rows`
is the per-GPU memory knob, and gradient accumulation makes up the difference.
Each run writes `config.yaml`, `info.json`, `metrics.jsonl` and `ckpt/` to `train.run_dir`.

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/pytest
```
