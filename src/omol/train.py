"""Train the force transformer.

Single GPU / CPU:   python -m omol.train configs/debug.yaml
Multi-GPU:          torchrun --nproc_per_node=2 -m omol.train configs/base.yaml --set train.parallel=fsdp

Resumes automatically from <run_dir>/ckpt if present. If OMOL_DEADLINE (unix
time) is set, it checkpoints and exits with code 3 once that time passes, so the
launcher can requeue; scripts/<cluster>/train.sbatch sets it from the job's end time.
SIGTERM / SIGUSR1 trigger the same checkpoint-and-exit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from omol.config import Config, load_config
from omol.data.batching import Batch, PackedBatches
from omol.data.packed import PackedSplit
from omol.model import ForceTransformer, count_params, force_loss
from omol.rollout import consistency_scale, verlet_energy_change

EXIT_REQUEUE = 3
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


# ------------------------------------------------------------------ setup


class Dist:
    def __init__(self):
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.rank = int(os.environ.get("RANK", 0))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.device = torch.device("cpu")
        if self.world > 1:
            dist.init_process_group("nccl" if self.device.type == "cuda" else "gloo")

    @property
    def main(self) -> bool:
        return self.rank == 0

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        if self.world > 1:
            dist.all_reduce(t)
        return t

    def barrier(self):
        if self.world > 1:
            dist.barrier()


def expand(p: str) -> str:
    out = os.path.expandvars(p)
    if "$" in out:
        raise ValueError(f"unexpanded variable in path {p!r}; source scripts/<cluster>/env.sh or set it")
    return out


def build_model(cfg: Config, d: Dist):
    model = ForceTransformer(cfg.model).to(d.device)
    raw = model
    dtype = DTYPES[cfg.train.precision]
    if cfg.train.parallel == "fsdp" and d.world > 1:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mp = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32)
        for blk in model.blocks:
            fully_shard(blk, mp_policy=mp)
        # The position embedding stays fp32 (see ForceTransformer.forward).
        fp32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
        fully_shard(model.pos, mp_policy=fp32)
        if model.energy is not None:
            fully_shard(model.energy, mp_policy=fp32)  # potential head stays fp32 (rollout loss)
        fully_shard(model, mp_policy=mp)
    if cfg.train.compile and d.device.type == "cuda":
        for blk in raw.blocks:
            blk.compile(dynamic=False)
    if cfg.train.parallel == "ddp" and d.world > 1:
        if cfg.rollout.weight > 0:
            raise NotImplementedError("rollout loss runs two forwards per backward; use train.parallel=fsdp on >1 GPU")
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[d.local_rank])
    return model, raw


def rollout_terms(cfg, model, raw, b, mask, pred, energy, force_rms, pos_rms, generator=None) -> dict:
    """Per-molecule energy change (eV) over one Verlet step, from the model outputs at b.positions."""
    e_scale = force_rms * pos_rms  # model potential units -> eV

    def forward(pos_angstrom):
        f, e = model(b.atomic_numbers, pos_angstrom / pos_rms, b.charge, b.spin, b.mol_id, mask=mask, return_energy=True)
        return f * force_rms, e * e_scale

    return verlet_energy_change(
        forward, b.atomic_numbers, b.positions * pos_rms, b.mol_id, pred * force_rms, energy * e_scale,
        cfg.rollout.temperature, cfg.rollout.dt, generator,
    )


def build_optimizer(cfg: Config, raw: ForceTransformer):
    o = cfg.optim
    decay, no_decay = [], []
    embeds = {id(raw.elem.weight), id(raw.charge.weight), id(raw.spin.weight)}
    for p in raw.parameters():
        (decay if p.ndim >= 2 and id(p) not in embeds else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": o.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if o.name == "adamw":
        fused = next(raw.parameters()).device.type == "cuda"
        return torch.optim.AdamW(groups, lr=o.lr, betas=o.betas, eps=o.eps, fused=fused)
    if o.name == "adamw8bit":
        try:
            from torchao.optim import AdamW8bit
        except ImportError:
            from torchao.prototype.low_bit_optim import AdamW8bit
        return AdamW8bit(groups, lr=o.lr, betas=o.betas, eps=o.eps)
    raise ValueError(f"unknown optimizer {o.name}")


def warmup_steps(cfg: Config, total_steps: int) -> int:
    o = cfg.optim
    return o.warmup_steps if o.warmup_steps > 0 else round(o.warmup_frac * total_steps)


def lr_lambda(cfg: Config, total_steps: int):
    o = cfg.optim
    warmup = warmup_steps(cfg, total_steps)

    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if o.schedule == "cosine":
            t = min(1.0, (step - warmup) / max(1, total_steps - warmup))
            return o.min_lr_ratio + (1 - o.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))
        if o.schedule == "wsd":
            decay_start = total_steps - int(o.decay_frac * total_steps)
            if step < decay_start:
                return 1.0
            t = min(1.0, (step - decay_start) / max(1, total_steps - decay_start))
            return 1.0 - (1 - o.min_lr_ratio) * t
        raise ValueError(f"unknown schedule {o.schedule}")

    return f


def make_scaler(cfg: Config, d: Dist):
    enabled = cfg.train.precision == "fp16" and d.device.type == "cuda"
    if cfg.train.parallel == "fsdp" and d.world > 1:
        # Syncs the inf/nan check across ranks, which hold different gradient shards.
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

        return ShardedGradScaler(enabled=enabled)
    return torch.amp.GradScaler(d.device.type, enabled=enabled)


def autocast(cfg: Config, d: Dist):
    if cfg.train.precision == "fp32":
        return nullcontext()
    return torch.autocast(d.device.type, dtype=DTYPES[cfg.train.precision])


# ------------------------------------------------------------------ checkpointing


def ckpt_dir(cfg: Config) -> Path:
    return Path(expand(cfg.train.run_dir)) / "ckpt"


def save_checkpoint(cfg, d, model, raw, opt, sched, scaler, state: dict):
    path = ckpt_dir(cfg)
    if cfg.train.parallel == "fsdp" and d.world > 1:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict

        msd, osd = get_state_dict(model, opt)
        tmp = path.with_name("ckpt.tmp")
        dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(tmp))
        if d.main:
            torch.save({"sched": sched.state_dict(), "scaler": scaler.state_dict(), "state": state}, tmp / "extra.pt")
    else:
        tmp = path.with_name("ckpt.tmp")
        if d.main:
            tmp.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": raw.state_dict(),
                    "optim": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                    "state": state,
                },
                tmp / "ckpt.pt",
            )
    d.barrier()
    if d.main:  # swap in atomically-ish: a crash mid-save leaves the previous ckpt intact
        old = path.with_name("ckpt.old")
        if path.exists():
            path.rename(old)
        tmp.rename(path)
        if old.exists():
            import shutil

            shutil.rmtree(old)
    d.barrier()


def load_checkpoint(cfg, d, model, raw, opt, sched, scaler) -> dict | None:
    path = ckpt_dir(cfg)
    if not path.exists():
        old = path.with_name("ckpt.old")  # crashed between the two renames
        if old.exists():
            path = old
        else:
            return None
    if cfg.train.parallel == "fsdp" and d.world > 1:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

        msd, osd = get_state_dict(model, opt)
        sd = {"model": msd, "optim": osd}
        dcp.load(sd, checkpoint_id=str(path))
        set_state_dict(model, opt, model_state_dict=sd["model"], optim_state_dict=sd["optim"])
        extra = torch.load(path / "extra.pt", map_location="cpu", weights_only=False)
    else:
        extra = torch.load(path / "ckpt.pt", map_location=d.device, weights_only=False)
        raw.load_state_dict(extra["model"])
        opt.load_state_dict(extra["optim"])
    sched.load_state_dict(extra["sched"])
    scaler.load_state_dict(extra["scaler"])
    return extra["state"]


# ------------------------------------------------------------------ eval


@torch.no_grad()
def evaluate(cfg, d, model, raw, rotate: bool) -> dict:
    val = PackedSplit(expand(cfg.data.val))
    subset = None
    if cfg.data.val_molecules and cfg.data.val_molecules < len(val):
        subset = np.sort(np.random.default_rng(cfg.data.val_seed).choice(len(val), cfg.data.val_molecules, replace=False))
    ds = PackedBatches(
        expand(cfg.data.val), rows=cfg.data.micro_rows, row_len=cfg.data.row_len, shuffle=False,
        rotate=rotate, seed=cfg.data.val_seed, rank=d.rank, world_size=d.world, subset=subset, drop_last=False,
    )
    # Normalize with the training split's force_rms (val meta records the same value).
    scale = ds.force_scale
    use_rollout = cfg.rollout.weight > 0
    gen = torch.Generator(device=d.device)
    # [sum dH^2, sum dK^2, molecules, fp16-vs-fp32 sum (dH16 - dH32)^2, molecules in that check]
    rsums = torch.zeros(5, dtype=torch.float64, device=d.device)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=min(2, cfg.data.num_workers),
                                         pin_memory=d.device.type == "cuda")
    model.eval()
    sums = torch.zeros(3, dtype=torch.float64, device=d.device)  # [sum L2 err, sum |component err|, n_atoms]
    for k, b in enumerate(loader):
        b = b.to(d.device)
        if use_rollout and b.n_atoms:
            mask = raw.build_mask(b.mol_id)
            gen.manual_seed(cfg.data.val_seed * 100_003 + k * d.world + d.rank)
            with autocast(cfg, d):
                pred, energy = model(b.atomic_numbers, b.positions, b.charge, b.spin, b.mol_id, mask=mask, return_energy=True)
                ro = rollout_terms(cfg, model, raw, b, mask, pred, energy, scale, ds.pos_scale, gen)
            rsums[0] += ro["dH"].double().pow(2).sum()
            rsums[1] += ro["dK"].double().pow(2).sum()
            rsums[2] += len(ro["dH"])
            if k == 0:  # numerical noise floor: the same step with the whole model in fp32
                gen.manual_seed(cfg.data.val_seed * 100_003 + k * d.world + d.rank)
                p32, e32 = model(b.atomic_numbers, b.positions, b.charge, b.spin, b.mol_id, mask=mask, return_energy=True)
                ro32 = rollout_terms(cfg, model, raw, b, mask, p32, e32, scale, ds.pos_scale, gen)
                rsums[3] += (ro["dH"] - ro32["dH"]).double().pow(2).sum()
                rsums[4] += len(ro["dH"])
        else:
            with autocast(cfg, d):
                pred = model(b.atomic_numbers, b.positions, b.charge, b.spin, b.mol_id)
        real = (b.mol_id >= 0).unsqueeze(-1)
        diff = (pred - b.forces) * real
        sums[0] += torch.linalg.vector_norm(diff, dim=-1).sum().double()
        sums[1] += diff.abs().sum().double()
        sums[2] += b.n_atoms
    d.all_reduce(sums)
    model.train()
    n = sums[2].item()
    mev = scale * 1000  # normalized units -> meV/A
    tag = "val_rot" if rotate else "val"
    out = {f"{tag}/force_l2_mev": sums[0].item() / n * mev, f"{tag}/force_mae_mev": sums[1].item() / (3 * n) * mev, f"{tag}/n_atoms": n}
    if use_rollout:
        d.all_reduce(rsums)
        out[f"{tag}/rollout_dH_rms_mev"] = math.sqrt(rsums[0].item() / max(1, rsums[2].item())) * 1000
        out[f"{tag}/rollout_dK_rms_mev"] = math.sqrt(rsums[1].item() / max(1, rsums[2].item())) * 1000
        out[f"{tag}/rollout_fp16_err_mev"] = math.sqrt(rsums[3].item() / max(1, rsums[4].item())) * 1000
    return out


# ------------------------------------------------------------------ main loop


def train(cfg: Config) -> None:
    d = Dist()
    torch.manual_seed(cfg.train.seed + d.rank)
    run_dir = Path(expand(cfg.train.run_dir))
    D = cfg.data

    per_step = D.micro_rows * d.world
    if D.batch_rows % per_step:
        raise ValueError(f"batch_rows={D.batch_rows} must be a multiple of micro_rows*world={per_step}")
    accum = D.batch_rows // per_step

    model, raw = build_model(cfg, d)
    opt = build_optimizer(cfg, raw)
    scaler = make_scaler(cfg, d)

    def epoch_data(epoch: int, start: int) -> PackedBatches:
        return PackedBatches(
            expand(D.train), rows=D.micro_rows, row_len=D.row_len, seed=cfg.train.seed, epoch=epoch,
            rank=d.rank, world_size=d.world, rotate=D.rotate, start=start,
        )

    first = epoch_data(0, 0)
    steps_per_epoch = len(first) // accum
    total_steps = cfg.train.max_steps or int(cfg.train.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg, total_steps))

    state = load_checkpoint(cfg, d, model, raw, opt, sched, scaler) or {"step": 0, "epoch": 0, "batch": 0}
    n_params = count_params(raw)
    if d.main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        info = {
            "params_non_embedding": n_params, "params_total": count_params(raw, non_embedding=False),
            "world": d.world, "accum": accum, "atoms_slots_per_step": D.batch_rows * D.row_len,
            "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "warmup_steps": warmup_steps(cfg, total_steps), "resumed_from": state,
        }
        print(json.dumps(info, indent=2), flush=True)
        (run_dir / "info.json").write_text(json.dumps(info, indent=2))
    log = open(run_dir / "metrics.jsonl", "a") if d.main else None
    wb = None
    if cfg.train.wandb and d.main:
        import wandb

        wb = wandb.init(project=cfg.train.wandb_project, name=run_dir.name, dir=str(run_dir), config=cfg.to_dict(),
                        id=run_dir.name, resume="allow")

    def emit(rec: dict):
        # torchao's 8-bit AdamW keeps lr as a tensor, so get_last_lr() returns tensors; log plain numbers.
        rec.update({k: v.item() for k, v in rec.items() if isinstance(v, torch.Tensor)})
        if d.main:
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if wb:
                wb.log(rec, step=rec["step"])

    stop = {"flag": False}
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(flag=True))
    deadline = float(os.environ.get("OMOL_DEADLINE", "inf"))

    def checkpoint():
        save_checkpoint(cfg, d, model, raw, opt, sched, scaler, dict(state))

    force_rms, pos_rms = first.force_scale, first.pos_scale
    ro_cfg = cfg.rollout
    ro_norm = consistency_scale(ro_cfg.temperature, ro_cfg.dt) * force_rms ** 2
    gen = torch.Generator(device=d.device)
    model.train()
    step = state["step"]
    t_last, atoms_since, data_wait = time.time(), 0, 0.0
    # Since last log: [sum L2 err, sum |component err|, atoms, sum dH^2, sum dK^2, rollout molecules]
    loss_acc = torch.zeros(6, dtype=torch.float64, device=d.device)

    while step < total_steps:
        ds = first if (state["epoch"] == 0 and state["batch"] == 0) else epoch_data(state["epoch"], state["batch"])
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=D.num_workers, pin_memory=d.device.type == "cuda",
                                             prefetch_factor=4 if D.num_workers else None)
        it = iter(loader)
        while step < total_steps:
            micro: list[Batch] = []
            t_wait = time.perf_counter()
            for _ in range(accum):
                b = next(it, None)
                if b is None:
                    break
                micro.append(b)
            data_wait += time.perf_counter() - t_wait
            if len(micro) < accum:  # epoch exhausted; drop partial step
                break

            # Normalize by real atoms in the whole step, across micro-batches and ranks.
            n_atoms = d.all_reduce(torch.tensor(float(sum(b.n_atoms for b in micro)), device=d.device)).item()
            use_rollout = ro_cfg.weight > 0 and step % ro_cfg.every == 0
            if use_rollout:  # the rollout term is a mean over molecules of the whole step
                n_mols = d.all_reduce(torch.tensor(float(sum(int(b.mol_id.max()) + 1 for b in micro if b.n_atoms)),
                                                   device=d.device)).item()
            for i, b in enumerate(micro):
                b = b.to(d.device)
                last = i == accum - 1
                sync = nullcontext() if last or not isinstance(model, torch.nn.parallel.DistributedDataParallel) else model.no_sync()
                with sync:
                    ro = None
                    if use_rollout and b.n_atoms:
                        mask = raw.build_mask(b.mol_id)
                        gen.manual_seed(((cfg.train.seed * 1_000_003 + step) * 64 + i) * d.world + d.rank)
                        with autocast(cfg, d):
                            pred, energy = model(b.atomic_numbers, b.positions, b.charge, b.spin, b.mol_id,
                                                 mask=mask, return_energy=True)
                            ro = rollout_terms(cfg, model, raw, b, mask, pred, energy, force_rms, pos_rms, gen)
                    else:
                        with autocast(cfg, d):
                            pred = model(b.atomic_numbers, b.positions, b.charge, b.spin, b.mol_id)
                    loss = force_loss(pred, b.forces, b.mol_id, n_atoms)
                    total = loss
                    if ro is not None:
                        # Squared energy change per molecule, divided by the coefficients of its expansion
                        # (kT dt^2) and force_rms^2: the mass-weighted consistency loss sum_i |F_i + dV/dr_i|^2 / m_i
                        # in force_rms units and amu, averaged over the step's molecules. Independent of T and dt.
                        total = loss + ro_cfg.weight * ro["dH"].pow(2).sum() / (n_mols * ro_norm)
                    # DDP/FSDP average gradients over ranks; multiply back to get the sum-normalized loss.
                    scaler.scale(total * d.world).backward()
                with torch.no_grad():
                    loss_acc[0] += loss.detach().double() * n_atoms
                    loss_acc[1] += ((pred.detach() - b.forces).abs() * (b.mol_id >= 0).unsqueeze(-1)).sum().double()
                    loss_acc[2] += b.n_atoms
                    if ro is not None:
                        loss_acc[3] += ro["dH"].detach().double().pow(2).sum()
                        loss_acc[4] += ro["dK"].detach().double().pow(2).sum()
                        loss_acc[5] += len(ro["dH"])
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.optim.grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            state.update(step=step, batch=state["batch"] + accum * d.world)
            atoms_since += n_atoms

            if step % cfg.train.log_every == 0 or step == total_steps:
                d.all_reduce(loss_acc)
                dt = time.time() - t_last
                rec = {
                    "step": step, "epoch": state["epoch"] + state["batch"] / max(1, ds.n_global),
                    "lr": float(sched.get_last_lr()[0]),
                    "train/force_l2_mev": (loss_acc[0] / loss_acc[2]).item() * force_rms * 1000,
                    "train/force_mae_mev": (loss_acc[1] / (3 * loss_acc[2])).item() * force_rms * 1000,
                    "grad_norm": float(gnorm), "loss_scale": scaler.get_scale() if scaler.is_enabled() else 1.0,
                    "atoms_per_s": atoms_since / dt,
                    # Fraction of wall time spent waiting for the data loader (near 1 = input-bound).
                    "data_wait_frac": data_wait / dt,
                    # Model FLOPs, counting the rollout's extra forward+backward pass when enabled.
                    "tflops": 6 * n_params * atoms_since * (1 + (ro_cfg.weight > 0) / ro_cfg.every) / dt / 1e12,
                }
                if loss_acc[5] > 0:
                    rec["train/rollout_dH_rms_mev"] = math.sqrt(loss_acc[3].item() / loss_acc[5].item()) * 1000
                    rec["train/rollout_dK_rms_mev"] = math.sqrt(loss_acc[4].item() / loss_acc[5].item()) * 1000
                if d.device.type == "cuda":
                    rec["mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                emit(rec)
                if d.main:
                    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
                if not math.isfinite(rec["train/force_l2_mev"]):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                loss_acc.zero_()
                t_last, atoms_since, data_wait = time.time(), 0, 0.0

            if step % cfg.train.eval_every == 0 or step == total_steps:
                rec = {"step": step, **evaluate(cfg, d, model, raw, rotate=False)}
                if cfg.train.eval_rotate:
                    rec.update(evaluate(cfg, d, model, raw, rotate=True))
                emit(rec)
                if d.main:
                    print(json.dumps(rec), flush=True)
                t_last = time.time()

            want_stop = stop["flag"] or time.time() > deadline
            stop_now = d.all_reduce(torch.tensor(float(want_stop), device=d.device)).item() > 0
            if step % cfg.train.ckpt_every == 0 or step == total_steps or stop_now:
                checkpoint()
                t_last = time.time()
            if stop_now:
                if d.main:
                    print(f"time limit / signal: checkpointed at step {step}, exiting for requeue", flush=True)
                if d.world > 1:
                    dist.destroy_process_group()
                sys.exit(EXIT_REQUEUE)
        else:
            break
        state.update(epoch=state["epoch"] + 1, batch=0)

    if d.main:
        print("done", flush=True)
        (run_dir / "DONE").touch()
    if d.world > 1:
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. optim.lr=1e-3")
    args = ap.parse_args()
    train(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
