"""Read packed OMol25 splits written by omol.data.convert.

Arrays are memory-mapped from disk and live in host memory (page cache); only
the batches the training loop moves with .to(device) ever reach the GPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Molecule:
    atomic_numbers: np.ndarray  # uint8 [n]
    positions: np.ndarray  # float32 [n, 3]
    forces: np.ndarray  # float32 [n, 3]
    charge: int
    spin: int


class PackedSplit:
    def __init__(self, path: str | Path, in_memory: bool = False):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        mode = None if in_memory else "r"
        load = lambda name: np.load(self.path / f"{name}.npy", mmap_mode=mode)  # noqa: E731
        self.atomic_numbers = load("atomic_numbers")
        self.positions = load("positions")
        self.forces = load("forces")
        self.charge = np.load(self.path / "charge.npy")
        self.spin = np.load(self.path / "spin.npy")
        self.offsets = np.load(self.path / "offsets.npy")
        self.natoms = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> Molecule:
        a, b = self.offsets[i], self.offsets[i + 1]
        return Molecule(
            atomic_numbers=np.asarray(self.atomic_numbers[a:b]),
            positions=np.asarray(self.positions[a:b]),
            forces=np.asarray(self.forces[a:b]),
            charge=int(self.charge[i]),
            spin=int(self.spin[i]),
        )

    @property
    def force_rms(self) -> float:
        return float(self.meta["normalization"]["force_rms"])

    @property
    def pos_rms(self) -> float:
        """Per-component RMS of molecule-centered coordinates (Angstrom), from the training split."""
        try:
            return float(self.meta["normalization"]["pos_rms"])
        except KeyError:
            raise KeyError(
                f"{self.path}/meta.json has no pos_rms; rerun omol.data.convert on this split "
                "(it skips the conversion and only adds the missing stats)"
            ) from None
