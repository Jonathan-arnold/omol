"""Plain transformer for direct force prediction.

Each atom is a token. Token embedding = element embedding + Linear(centered xyz)
+ charge embedding + spin embedding. No positional encoding (atoms are a set),
no geometric attention bias, no equivariance: geometry enters only through the
raw coordinates. Attention is restricted to atoms of the same molecule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_ELEMENTS = 100  # atomic numbers 1..99, 0 = pad
N_CHARGE = 32  # charge + CHARGE_OFFSET (see omol.data.batching)
N_SPIN = 16  # spin multiplicity 0..15


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 4
    head_dim: int = 64
    ffn_mult: float = 8 / 3  # SwiGLU hidden = ffn_mult * d_model, rounded to ffn_round
    ffn_round: int = 64
    attn_impl: str = "flex"  # "flex" (block-sparse, CUDA) or "sdpa" (dense mask, any device)
    checkpoint: bool = False  # activation checkpointing per block
    init_std: float = 0.02
    energy_head: bool = False  # per-atom scalar potential head (training-time rollout loss only)

    @property
    def n_heads(self) -> int:
        assert self.d_model % self.head_dim == 0, "d_model must be a multiple of head_dim"
        return self.d_model // self.head_dim

    @property
    def d_ffn(self) -> int:
        return int(math.ceil(self.ffn_mult * self.d_model / self.ffn_round) * self.ffn_round)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize in fp32 for fp16 safety, return in input dtype.
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.hd = cfg.n_heads, cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # QK-norm keeps attention logits bounded (important in fp16).
        self.q_norm = RMSNorm(cfg.head_dim)
        self.k_norm = RMSNorm(cfg.head_dim)
        self.impl = cfg.attn_impl

    def forward(self, x: torch.Tensor, mask) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.impl == "flex":
            y = _flex_attention()(q, k, v, block_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, L, D))


_FLEX = None


def _flex_attention():
    """flex_attention must run compiled to be fast (eager falls back to dense math)."""
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.d_ffn, bias=False)
        self.down = nn.Linear(cfg.d_ffn, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, mask) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask)
        return x + self.mlp(self.norm2(x))


class ForceTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.elem = nn.Embedding(N_ELEMENTS, d)
        self.pos = nn.Linear(3, d, bias=False)
        self.charge = nn.Embedding(N_CHARGE, d)
        self.spin = nn.Embedding(N_SPIN, d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 3, bias=False)
        # Optional per-atom potential V_i; the molecule's potential is the sum over its atoms. It is not
        # trained on energies, only through the rollout loss (omol.rollout) against the model's own forces.
        self.energy = nn.Linear(d, 1, bias=False) if cfg.energy_head else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = self.cfg.init_std
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=std)
        # Scale residual-branch outputs so the residual stream variance is depth-independent.
        for b in self.blocks:
            nn.init.normal_(b.attn.out.weight, std=std / math.sqrt(2 * self.cfg.n_layers))
            nn.init.normal_(b.mlp.down.weight, std=std / math.sqrt(2 * self.cfg.n_layers))
        # Coordinates arrive divided by the training set's coordinate RMS, so they are O(1) like the embeddings.
        nn.init.normal_(self.pos.weight, std=std)
        nn.init.zeros_(self.head.weight)
        if self.energy is not None:
            nn.init.zeros_(self.energy.weight)

    def build_mask(self, mol_id: torch.Tensor):
        """Attention mask: atoms attend only within their molecule (pads attend to pads)."""
        if self.cfg.attn_impl == "flex":
            from torch.nn.attention.flex_attention import create_block_mask

            def same_mol(b, h, q, kv):
                return mol_id[b, q] == mol_id[b, kv]

            B, L = mol_id.shape
            return create_block_mask(same_mol, B, None, L, L, device=mol_id.device)
        return (mol_id[:, None, :, None] == mol_id[:, None, None, :])  # [B, 1, L, L] bool

    def forward(self, atomic_numbers, positions, charge, spin, mol_id, mask=None, return_energy: bool = False):
        """Forces [B, L, 3] in units of force_rms; with return_energy also per-atom potential [B, L]
        (fp32, zero on pads) in units of force_rms * pos_rms."""
        if mask is None:
            mask = self.build_mask(mol_id)
        # Position embedding in fp32 with autocast off: in fp16 a 10 A coordinate is only resolved to
        # ~0.008 A, which would put a floor of tens of meV/A under the force error for large molecules.
        with torch.autocast(device_type=positions.device.type, enabled=False):
            p = self.pos(positions.float())
        x = self.elem(atomic_numbers) + p
        x = x + self.charge(charge) + self.spin(spin)
        for blk in self.blocks:
            if self.cfg.checkpoint and self.training:
                x = checkpoint(blk, x, mask, use_reentrant=False)
            else:
                x = blk(x, mask)
        h = self.norm(x)
        forces = self.head(h).float()  # [B, L, 3], in units of force_rms
        if not return_energy:
            return forces
        # fp32: the rollout loss takes differences of potentials from two nearby geometries.
        with torch.autocast(device_type=h.device.type, enabled=False):
            e = self.energy(h.float()).squeeze(-1) * (mol_id >= 0)
        return forces, e


def count_params(model: nn.Module, non_embedding: bool = True) -> int:
    """Parameter count. non_embedding excludes the element/charge/spin lookup tables."""
    n = sum(p.numel() for p in model.parameters())
    if non_embedding and isinstance(model, ForceTransformer):
        n -= sum(p.numel() for p in (model.elem.weight, model.charge.weight, model.spin.weight))
    return n


def force_loss(pred: torch.Tensor, target: torch.Tensor, mol_id: torch.Tensor, denom: float) -> torch.Tensor:
    """Sum over real atoms of the per-atom L2 force error, divided by `denom`.

    `denom` is the total real-atom count of the whole effective batch (all
    micro-batches and ranks), so gradient accumulation does not reweight atoms.
    """
    err = torch.linalg.vector_norm(pred - target, dim=-1)
    return (err * (mol_id >= 0)).sum() / denom
