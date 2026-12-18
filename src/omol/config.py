"""Run configuration: YAML file + command-line overrides.

    python -m omol.train configs/debug.yaml --set optim.lr=1e-3 --set model.d_model=128
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from omol.model import ModelConfig


@dataclass
class DataConfig:
    train: str = "${OMOL_PACKED}/train_4M"
    val: str = "${OMOL_PACKED}/val"
    row_len: int = 512  # atom slots per row; must be >= largest molecule (350)
    micro_rows: int = 32  # rows per GPU per micro-batch (memory knob)
    batch_rows: int = 64  # rows per optimizer step across all GPUs (the swept batch size)
    rotate: bool = True  # random rotation augmentation in training
    num_workers: int = 4
    val_molecules: int = 50_000  # fixed random val subset for periodic eval (0 = full split)
    val_seed: int = 1234


@dataclass
class OptimConfig:
    name: str = "adamw8bit"  # adamw | adamw8bit (torchao)
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.01  # applied to matrices only (not norms / embeddings)
    grad_clip: float = 1.0
    schedule: str = "cosine"  # cosine | wsd (warmup-stable-decay)
    warmup_frac: float = 0.05  # linear warmup over this fraction of total steps
    warmup_steps: int = 0  # >0 overrides warmup_frac with a fixed step count
    decay_frac: float = 0.2  # wsd only: fraction of steps in the final linear decay


@dataclass
class TrainConfig:
    run_dir: str = "${OMOL_SCRATCH}/runs/debug"
    epochs: float = 1.0
    max_steps: int = 0  # >0 overrides epochs
    precision: str = "fp16"  # fp16 | bf16 | fp32 (autocast dtype; master weights stay fp32)
    parallel: str = "ddp"  # ddp | fsdp (ddp also covers a single GPU)
    compile: bool = True
    seed: int = 0
    log_every: int = 20
    eval_every: int = 1000
    ckpt_every: int = 1000
    eval_rotate: bool = False  # also report val error under random rotations
    wandb: bool = False
    wandb_project: str = "omol-scaling"


@dataclass
class RolloutConfig:
    """Energy-conservation loss: one velocity-Verlet step under the model's own forces, penalizing the
    change in H = V + K per molecule, where V is the model's potential head (never fit to energies)."""
    weight: float = 0.0  # lambda on the per-atom consistency loss sum dH^2 / (kT dt^2 force_rms^2 N_atoms); 0 disables
    temperature: float = 300.0  # K, Maxwell-Boltzmann initial velocities
    dt: float = 0.5  # fs
    every: int = 1  # apply on every k-th optimizer step


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, d: dict):
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d) - set(names)
    if unknown:
        raise KeyError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kw = {}
    for k, v in d.items():
        t = names[k].type
        sub = {"ModelConfig": ModelConfig, "DataConfig": DataConfig, "OptimConfig": OptimConfig, "TrainConfig": TrainConfig,
               "RolloutConfig": RolloutConfig}
        if isinstance(v, dict) and isinstance(t, str) and t in sub:
            v = _build(sub[t], v)
        elif isinstance(v, list):
            v = tuple(float(x) if isinstance(x, str) else x for x in v)
        elif t in ("float", float) and isinstance(v, (str, int)) and not isinstance(v, bool):
            v = float(v)  # YAML 1.1 reads "1e-3" as a string
        elif t in ("int", int) and isinstance(v, str):
            v = int(float(v))
        kw[k] = v
    return cls(**kw)


def load_config(path: str | Path | None = None, overrides: list[str] = ()) -> Config:
    d: dict = yaml.safe_load(Path(path).read_text()) if path else {}
    d = d or {}
    for o in overrides:
        key, _, val = o.partition("=")
        if not _:
            raise ValueError(f"override must be key=value: {o}")
        node = d
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    cfg = _build(Config, d)
    if cfg.rollout.weight > 0:
        cfg.model.energy_head = True
    return cfg
