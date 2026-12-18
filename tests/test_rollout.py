import math

import pytest
import torch

from omol.model import ForceTransformer, ModelConfig
from omol.rollout import MASSES, consistency_scale, verlet_energy_change


def _system(B=2, L=16, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    z = torch.randint(1, 9, (B, L), generator=g)
    mol_id = torch.arange(B).repeat_interleave(L).view(B, L).clone()
    mol_id[:, -3:] = -1  # padding
    z[mol_id < 0] = 0
    pos = torch.randn(B, L, 3, generator=g, dtype=dtype) * 2
    return z, pos, mol_id


def _dH_rms(field, dt, T=3000.0):
    z, pos, mol_id = _system()
    f0, e0 = field(pos)
    out = verlet_energy_change(field, z, pos, mol_id, f0, e0, T, dt, torch.Generator().manual_seed(1))
    assert out["dH"].shape == (2,)
    return out["dH"].pow(2).mean().sqrt().item()


def harmonic(pos, k=5.0):  # conservative: V = sum k r^2 / 2, F = -k r
    return -k * pos, 0.5 * k * pos.pow(2).sum(-1)


def rotational(pos, c=5.0):  # non-conservative: F = c (-y, x, 0), no potential
    f = torch.stack([-c * pos[..., 1], c * pos[..., 0], torch.zeros_like(pos[..., 0])], -1)
    return f, torch.zeros_like(pos[..., 0])


def test_conservative_error_is_third_order():
    ratio = _dH_rms(harmonic, 0.1) / _dH_rms(harmonic, 0.05)  # omega*dt << 1 for these masses
    assert ratio == pytest.approx(8, rel=0.25)


def test_nonconservative_error_is_first_order_and_larger():
    ratio = _dH_rms(rotational, 0.2) / _dH_rms(rotational, 0.1)
    assert ratio == pytest.approx(2, rel=0.15)
    assert _dH_rms(rotational, 0.5) > 100 * _dH_rms(harmonic, 0.5)


def test_scaled_dH2_matches_consistency_loss():
    # E[dH^2] / (kT dt^2) -> sum_i |F_i + dV/dr_i|^2 / m_i; rotational field has V = 0.
    T, dt = 300.0, 0.01
    z, pos, mol_id = _system(B=4000)
    f0, e0 = rotational(pos)
    out = verlet_energy_change(rotational, z, pos, mol_id, f0, e0, T, dt, torch.Generator().manual_seed(2))
    real = (mol_id >= 0).unsqueeze(-1)
    target = (f0.pow(2) / MASSES.to(pos)[z].unsqueeze(-1) * real).sum((1, 2))
    ratio = (out["dH"].pow(2) / consistency_scale(T, dt)).mean() / target.mean()
    assert ratio.item() == pytest.approx(1, rel=0.06)


def test_loss_trains_both_heads():
    torch.manual_seed(0)
    model = ForceTransformer(ModelConfig(d_model=64, n_layers=2, head_dim=32, attn_impl="sdpa", energy_head=True))
    # Give the zero-initialized heads a start so gradients are not trivially zero.
    torch.nn.init.normal_(model.head.weight, std=0.02)
    torch.nn.init.normal_(model.energy.weight, std=0.02)
    z, pos, mol_id = _system(dtype=torch.float32)
    charge, spin = torch.full_like(z, 16), torch.ones_like(z)

    def field(p):
        return model(z, p, charge, spin, mol_id, return_energy=True)

    f0, e0 = field(pos)
    out = verlet_energy_change(field, z, pos, mol_id, f0, e0, 3000.0, 1.0, torch.Generator().manual_seed(0))
    out["dH"].pow(2).sum().backward()
    for name in ("head", "energy"):
        g = getattr(model, name).weight.grad
        assert g is not None and g.abs().sum() > 0, name
    assert model.blocks[0].mlp.down.weight.grad.abs().sum() > 0
    assert math.isfinite(out["dH"].sum().item())
