"""Energy-conservation (rollout) loss.

Sample Maxwell-Boltzmann velocities, take one velocity-Verlet step with the model's forces, and
penalize the change in H = V + K per molecule, where V is the model's own potential head. For a
conservative force field F = -grad V the change is O(dt^3) per step; for a non-conservative one it is
O(dt). The loss trains both heads (gradients flow through r' and v' into the forces), needs no second
derivatives, and so keeps the compiled / FlexAttention fast path.

Units inside this module: Angstrom, fs, eV, amu.
"""

from __future__ import annotations

from typing import Callable

import torch

KB = 8.617333262e-5  # Boltzmann constant, eV/K
EV_PER_AMU = 9.648533212e-3  # (eV/amu) -> (Angstrom/fs)^2

# Standard atomic weights (amu), indexed by atomic number; index 0 (padding) set to 1.
MASSES = torch.tensor([
    1.0, 1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180,
    22.990, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078,
    44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38,
    69.723, 72.630, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224,
    92.906, 95.95, 97.0, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71,
    121.76, 127.60, 126.90, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91, 144.24,
    145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05,
    174.97, 178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59,
    204.38, 207.2, 208.98, 209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.04,
    231.04, 238.03, 237.0, 244.0, 243.0, 247.0, 247.0, 251.0, 252.0,
])  # Z = 0..99


def consistency_scale(temperature: float, dt: float) -> float:
    """Coefficient c with E_v[dH^2] = c * sum_i |F_i + dV/dr_i|^2 / m_i + O(dt^3) per molecule.

    To first order dH = dt * sum_i (F_i + dV/dr_i) . v_i, and Maxwell-Boltzmann velocities give
    E[v_i v_i^T] = kT / m_i (converted to (A/fs)^2). So dH^2 / c is the mass-weighted force/potential
    consistency loss (eV/A)^2 / amu, with temperature and dt divided out. Units: eV^2 / ((eV/A)^2/amu).
    """
    return KB * temperature * EV_PER_AMU * dt * dt


def per_molecule_sum(x: torch.Tensor, mol_id: torch.Tensor, n_mols: int) -> torch.Tensor:
    """Sum a per-atom quantity [B, L] over each molecule; mol_id is unique per molecule in the batch."""
    real = mol_id >= 0
    return torch.zeros(n_mols, dtype=x.dtype, device=x.device).index_add_(0, mol_id[real], x[real])


def verlet_energy_change(
    forward: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    atomic_numbers: torch.Tensor,
    positions: torch.Tensor,
    mol_id: torch.Tensor,
    forces0: torch.Tensor,
    energy0: torch.Tensor,
    temperature: float,
    dt: float,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """One velocity-Verlet step from `positions` (Angstrom) under the model's forces.

    forward(positions) -> (forces eV/A [B, L, 3], per-atom potential eV [B, L]) at displaced positions.
    forces0 / energy0 are the model outputs at `positions`. Returns per-molecule dH (eV) and its
    kinetic and potential parts. All arithmetic is fp32.
    """
    real = (mol_id >= 0).unsqueeze(-1)
    n_mols = int(mol_id.max().item()) + 1 if bool(real.any()) else 0
    m = MASSES.to(positions)[atomic_numbers].unsqueeze(-1)  # [B, L, 1], amu
    sigma = torch.sqrt(KB * temperature * EV_PER_AMU / m)  # Angstrom/fs per component
    v0 = torch.randn(positions.shape, device=positions.device, dtype=positions.dtype, generator=generator) * sigma * real
    a0 = forces0 / m * EV_PER_AMU  # Angstrom/fs^2
    # Not re-centered: a shift of the potential's path without the matching kinetic change would add a
    # spurious (net force x shift) term. The drift is ~0.01 A, negligible next to the coordinate scale.
    disp = (v0 * dt + 0.5 * a0 * dt * dt) * real
    forces1, energy1 = forward(positions + disp)
    v1 = v0 + 0.5 * (a0 + forces1 / m * EV_PER_AMU) * dt * real
    k0 = 0.5 * (m * v0 * v0).sum(-1) / EV_PER_AMU
    k1 = 0.5 * (m * v1 * v1).sum(-1) / EV_PER_AMU
    dK = per_molecule_sum(k1 - k0, mol_id, n_mols)
    dV = per_molecule_sum(energy1 - energy0, mol_id, n_mols)
    return {"dH": dK + dV, "dK": dK, "dV": dV}
