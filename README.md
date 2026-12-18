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

### On a cluster (Savio or Lawrencium)

Scripts are split by cluster. `scripts/<cluster>/` holds the Slurm jobs (account, partition, QoS,
GPU type) and `env.sh` (paths, conda module); `scripts/common/` holds everything shared, and its
setup and download scripts take the cluster name as their first argument. Both clusters use the same
scratch layout (`$OMOL_SCRATCH`, default `/global/scratch/users/$USER/omol`). On Lawrencium everything runs on the low-priority QoS under `lr_ninjaone`: training and the GPU
check on one H200 (`es2`, `es_lowprio`), conversion on `lr6` (`lr_lowprio`). Low-priority jobs can be
preempted; the Lawrencium jobs use `--requeue`, so Slurm restarts them and they resume from the last
checkpoint (training) or the finished chunks (conversion).

```bash
C=savio                                          # or: C=lawrencium
git clone https://github.com/Jonathan-arnold/omol.git && cd omol
bash scripts/common/setup_env.sh $C              # once: data env (fairchem, CPU) in scratch
CUDA_TAG=cu132 TORCH_VERSION=2.15.0 TORCHAO_VERSION=0.18.0 bash scripts/common/setup_train_env.sh $C  # once: training env (verified on Savio A40s)
sbatch scripts/$C/gpu_check.sbatch               # verify the training env on a GPU

# 1. Download (~39 GB, on the data transfer node, inside tmux; Savio: ssh dtn.brc.berkeley.edu). Public URLs, no login.
bash scripts/common/download.sh $C --dry-run
bash scripts/common/download.sh $C               # -> $OMOL_RAW/{train_4M,val}

# 2. Convert (compute node)
sbatch scripts/$C/convert.sbatch                 # reads $OMOL_RAW/{train_4M,val}, writes $OMOL_PACKED
```

To use the envs interactively: `source scripts/$C/env.sh data` (or `train`).

## Training

```bash
# Savio: 1 A40 by default; Lawrencium: 1 H200. 8 h jobs; checkpoints and resubmits itself at the time limit
sbatch scripts/savio/train.sbatch configs/debug.yaml
sbatch scripts/lawrencium/train.sbatch configs/debug.yaml
sbatch --gres=gpu:A40:2 --cpus-per-task=16 scripts/savio/train.sbatch configs/debug.yaml --set train.parallel=fsdp --set train.run_dir='${OMOL_SCRATCH}/runs/debug-fsdp'
```

Optional energy-conservation loss (`rollout.*`, off by default): the model gets a per-atom potential
head V (never fit to energies), takes one velocity-Verlet step under its own forces from
Maxwell-Boltzmann velocities, and penalizes the per-molecule change in H = V + K. Both heads train;
no second derivatives are needed. The weight multiplies sum over molecules of dH^2 / (kT dt^2 force_rms^2), divided by the atom count: to first order in dt, the per-atom mean of the mass-weighted consistency loss |F_i + dV/dr_i|^2 / m_i, independent of T and dt. Enable with `--set rollout.weight=0.1` (defaults: 300 K, dt 0.5 fs,
every step). Logs `train/rollout_dH_rms_mev`, `train/rollout_dK_rms_mev` (the kinetic change, i.e. the
signal scale) and, at eval, `val/rollout_fp16_err_mev` (fp16-vs-fp32 error of dH: the noise floor).

Configs are YAML (`src/omol/config.py` lists every field) with `--set key=value` overrides.
Batch size is `data.batch_rows` (rows of 512 atom slots per optimizer step); `data.micro_rows`
is the per-GPU memory knob, and gradient accumulation makes up the difference.
Each run writes `config.yaml`, `info.json`, `metrics.jsonl` and `ckpt/` to `train.run_dir`.

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/pytest
```
