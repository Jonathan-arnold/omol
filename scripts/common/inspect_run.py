"""Diagnose a trained run: activation scales of each input term and of the residual stream,
and whether the model's output still depends on the geometry.

    source scripts/<cluster>/env.sh train
    python scripts/common/inspect_run.py $OMOL_SCRATCH/runs/50m-lr1e-3 [$OMOL_SCRATCH/runs/50m-lr3e-3 ...]

Runs on CPU (a few val batches), so a login node is fine. Reads <run>/config.yaml and <run>/ckpt/ckpt.pt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from omol.config import load_config
from omol.data.batching import PackedBatches
from omol.data.packed import PackedSplit
from omol.model import ForceTransformer
from omol.train import expand


def rms(t: torch.Tensor, real: torch.Tensor) -> float:
    return t[real].float().pow(2).mean().sqrt().item()


@torch.no_grad()
def inspect(run: Path, rows: int = 8) -> None:
    cfg = load_config(run / "config.yaml")
    cfg.model.attn_impl = "sdpa"
    cfg.model.checkpoint = False
    model = ForceTransformer(cfg.model)
    state = torch.load(run / "ckpt" / "ckpt.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    step = state["state"]["step"]

    n_val = len(PackedSplit(expand(cfg.data.val)))
    ds = PackedBatches(expand(cfg.data.val), rows=rows, row_len=cfg.data.row_len, shuffle=False, rotate=False,
                       subset=np.arange(min(2000, n_val)), drop_last=False)
    b = next(iter(ds))
    real = b.mol_id >= 0

    terms = {
        "elem": model.elem(b.atomic_numbers),
        "pos": model.pos(b.positions),
        "charge": model.charge(b.charge),
        "spin": model.spin(b.spin),
    }
    if cfg.model.neighbor:
        terms["nbr_elem"], terms["nbr_pos"] = model.neighbor_terms(b.atomic_numbers, b.positions, b.mol_id)
    x = sum(terms.values())
    print(f"\n=== {run.name}  (step {step}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")
    print("input term RMS:  " + "  ".join(f"{k}={rms(v, real):.3g}" for k, v in terms.items())
          + f"  | sum={rms(x, real):.3g}")
    # Share of the summed input that varies with geometry (pos) vs. per-atom constants.
    print(f"pos share of input RMS: {rms(terms['pos'], real) / rms(x, real):.3f}")

    mask = model.build_mask(b.mol_id)
    line = []
    print("per block: attn/mlp output RMS | residual RMS | share of residual that is the same for every atom |"
          " top-3 |dims| as multiple of residual RMS | norm gain max (norm1/norm2)")
    for i, blk in enumerate(model.blocks):
        a = blk.attn(blk.norm1(x), mask)
        x = x + a
        m = blk.mlp(blk.norm2(x))
        x = x + m
        xr = x[real].float()
        r = xr.pow(2).mean().sqrt()
        common = xr.mean(0).pow(2).mean().sqrt() / r  # input-independent offset vs. total
        dim_rms = xr.pow(2).mean(0).sqrt()
        top = torch.topk(dim_rms, 3)
        tops = ",".join(f"d{j}:{v / r:.0f}x" for v, j in zip(top.values.tolist(), top.indices.tolist()))
        print(f"  L{i}: attn={rms(a, real):.3g} mlp={rms(m, real):.3g} | resid={r:.3g} | common={common:.3f} |"
              f" {tops} | gains {blk.norm1.weight.abs().max():.3g}/{blk.norm2.weight.abs().max():.3g}")
    print(f"final norm gain max={model.norm.weight.abs().max():.3g}")

    out = model(b.atomic_numbers, b.positions, b.charge, b.spin, b.mol_id)
    # Same atoms, randomly displaced by 0.1 x pos_rms: a geometry-blind model gives the same output.
    shifted = b.positions + 0.1 * torch.randn_like(b.positions) * real.unsqueeze(-1)
    out2 = model(b.atomic_numbers, shifted, b.charge, b.spin, b.mol_id)
    target = b.forces
    print(f"output RMS={rms(out, real):.3g}  target RMS={rms(target, real):.3g}  "
          f"output change under displacement={rms(out2 - out, real):.3g}")
    print("block weight RMS (attn qkv / attn out / mlp down):  " + "  ".join(
        f"L{i}={blk.attn.qkv.weight.float().pow(2).mean().sqrt():.3g}/{blk.attn.out.weight.float().pow(2).mean().sqrt():.3g}"
        f"/{blk.mlp.down.weight.float().pow(2).mean().sqrt():.3g}"
        for i, blk in enumerate(model.blocks)))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for r in sys.argv[1:]:
        inspect(Path(r))
