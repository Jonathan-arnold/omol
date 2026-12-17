"""Pack molecules into fixed-shape batches for the transformer.

A micro-batch is `rows` rows of `row_len` atom slots. Whole molecules are packed
into rows (never split), so every batch has the same shape [rows, row_len] and
torch.compile sees static shapes. Unused slots are padding (mol_id = -1).

The batch *plan* (which molecules go in which row of which batch) depends only on
the shuffled order and the per-molecule atom counts, so it is cheap to compute,
deterministic given (seed, epoch), and lets training resume mid-epoch exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from omol.data.packed import PackedSplit

PAD_MOL = -1
CHARGE_OFFSET = 16  # charge in [-16, 15] -> embedding index [0, 31]


def plan_batches(
    natoms: np.ndarray,
    order: np.ndarray,
    rows: int,
    row_len: int,
    max_skips: int = 16,
) -> "BatchPlan":
    """First-fit pack molecules (in `order`) into batches of `rows` rows.

    A molecule that fits in no row of the current batch is deferred to the next
    batch; the batch closes after `max_skips` consecutive deferrals. Every
    molecule appears exactly once.
    """
    if natoms[order].max() > row_len:
        raise ValueError(f"molecule with {natoms[order].max()} atoms exceeds row_len={row_len}")
    batches = []
    deferred: list[int] = []
    i, n = 0, len(order)
    while i < n or deferred:
        free = np.full(rows, row_len, dtype=np.int64)
        batch: list[list[int]] = [[] for _ in range(rows)]
        queue, deferred = deferred, []
        skips = 0
        while skips < max_skips:
            if queue:
                m = queue.pop(0)
            elif i < n:
                m = int(order[i])
                i += 1
            else:
                break
            k = natoms[m]
            fits = np.flatnonzero(free >= k)
            if len(fits):
                r = fits[0]
                batch[r].append(m)
                free[r] -= k
                skips = 0
            else:
                deferred.append(m)
                skips += 1
        deferred = queue + deferred
        batches.append(batch)
    return BatchPlan.from_lists(batches, rows)


@dataclass
class BatchPlan:
    """Flat-array batch plan: row r holds mols[row_ptr[r]:row_ptr[r+1]]; batch k is rows k*rows..(k+1)*rows."""

    mols: np.ndarray  # int64 [N_mols]
    row_ptr: np.ndarray  # int64 [n_batches * rows + 1]
    rows: int

    @classmethod
    def from_lists(cls, batches: list[list[list[int]]], rows: int) -> "BatchPlan":
        flat_rows = [row for b in batches for row in b]
        lens = np.fromiter((len(r) for r in flat_rows), dtype=np.int64, count=len(flat_rows))
        row_ptr = np.zeros(len(flat_rows) + 1, dtype=np.int64)
        np.cumsum(lens, out=row_ptr[1:])
        mols = np.fromiter((m for r in flat_rows for m in r), dtype=np.int64, count=int(row_ptr[-1]))
        return cls(mols, row_ptr, rows)

    def __len__(self) -> int:
        return (len(self.row_ptr) - 1) // self.rows

    def __getitem__(self, k: int) -> list[np.ndarray]:
        r0 = k * self.rows
        return [self.mols[self.row_ptr[r] : self.row_ptr[r + 1]] for r in range(r0, r0 + self.rows)]


def random_rotations(n: int, rng: np.random.Generator) -> np.ndarray:
    """n uniformly random rotation matrices [n, 3, 3] (QR of Gaussian, sign-fixed)."""
    q, r = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    det = np.linalg.det(q)
    q[:, :, 0] *= det[:, None]  # reflections -> rotations
    return q


@dataclass
class Batch:
    atomic_numbers: torch.Tensor  # int64 [B, L], 0 = pad
    positions: torch.Tensor  # float32 [B, L, 3], centered per molecule, divided by pos_rms
    forces: torch.Tensor  # float32 [B, L, 3], normalized by force_rms
    charge: torch.Tensor  # int64 [B, L], per-atom copy of molecule charge + CHARGE_OFFSET
    spin: torch.Tensor  # int64 [B, L], per-atom copy of spin multiplicity
    mol_id: torch.Tensor  # int64 [B, L], unique per molecule within the batch, -1 = pad
    n_atoms: int  # real (non-pad) atoms

    def to(self, device, non_blocking: bool = True) -> "Batch":
        kw = dict(device=device, non_blocking=non_blocking)
        return Batch(
            self.atomic_numbers.to(**kw),
            self.positions.to(**kw),
            self.forces.to(**kw),
            self.charge.to(**kw),
            self.spin.to(**kw),
            self.mol_id.to(**kw),
            self.n_atoms,
        )

    def pin_memory(self) -> "Batch":
        for name in ("atomic_numbers", "positions", "forces", "charge", "spin", "mol_id"):
            setattr(self, name, getattr(self, name).pin_memory())
        return self


def collate(
    split: PackedSplit,
    plan: list[np.ndarray],
    row_len: int,
    force_scale: float,
    rng: np.random.Generator | None,
    pos_scale: float = 1.0,
) -> Batch:
    """Materialize one planned batch. If rng is given, apply a random rotation per molecule.
    Positions are centered per molecule and divided by pos_scale; forces are divided by force_scale."""
    rows = len(plan)
    z = np.zeros((rows, row_len), dtype=np.int64)
    pos = np.zeros((rows, row_len, 3), dtype=np.float32)
    frc = np.zeros((rows, row_len, 3), dtype=np.float32)
    q = np.zeros((rows, row_len), dtype=np.int64)
    s = np.zeros((rows, row_len), dtype=np.int64)
    mid = np.full((rows, row_len), PAD_MOL, dtype=np.int64)

    mols = np.concatenate(plan)
    rot = random_rotations(len(mols), rng) if rng is not None and len(mols) else None
    j = 0
    off = split.offsets
    for r, row in enumerate(plan):
        c = 0
        for m in row.tolist():
            a, b = off[m], off[m + 1]
            k = b - a
            p = np.asarray(split.positions[a:b], dtype=np.float64)
            f = np.asarray(split.forces[a:b], dtype=np.float64)
            p = p - p.mean(0)
            if rot is not None:
                p, f = p @ rot[j].T, f @ rot[j].T
            z[r, c : c + k] = split.atomic_numbers[a:b]
            pos[r, c : c + k] = p / pos_scale
            frc[r, c : c + k] = f / force_scale
            q[r, c : c + k] = int(split.charge[m]) + CHARGE_OFFSET
            s[r, c : c + k] = int(split.spin[m])
            mid[r, c : c + k] = j
            c += k
            j += 1
    return Batch(
        torch.from_numpy(z),
        torch.from_numpy(pos),
        torch.from_numpy(frc),
        torch.from_numpy(q),
        torch.from_numpy(s),
        torch.from_numpy(mid),
        int(split.natoms[mols].sum()),
    )


class PackedBatches(torch.utils.data.IterableDataset):
    """Yields packed Batches for one (rank, epoch), sharded across ranks and loader workers.

    Batch k of the epoch's plan goes to rank k % world_size; within a rank, loader
    workers take turns. Use with DataLoader(batch_size=None). `start` skips the
    first `start` global batches (for resuming mid-epoch).
    """

    def __init__(
        self,
        path: str,
        rows: int,
        row_len: int = 512,
        seed: int = 0,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        rotate: bool = True,
        start: int = 0,
        subset: np.ndarray | None = None,
        drop_last: bool = True,
    ):
        self.path, self.rows, self.row_len = path, rows, row_len
        self.seed, self.epoch, self.rank, self.world_size = seed, epoch, rank, world_size
        self.shuffle, self.rotate, self.start = shuffle, rotate, start
        split = PackedSplit(path)
        self.force_scale = split.force_rms
        self.pos_scale = split.pos_rms
        idx = np.arange(len(split)) if subset is None else np.asarray(subset)
        if shuffle:
            idx = np.random.default_rng([seed, epoch]).permutation(idx)
        self.plan = plan_batches(split.natoms, idx, rows, row_len)
        # Every rank must see the same number of batches (collectives in DDP/FSDP).
        # Training drops the ragged tail; eval pads it with empty batches instead.
        n = len(self.plan)
        self.n_global = n - n % world_size if drop_last else -(-n // world_size) * world_size

    def __len__(self) -> int:
        return (self.n_global - self.start) // self.world_size

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (0, 1) if info is None else (info.id, info.num_workers)
        split = PackedSplit(self.path)  # per-worker mmap handles
        mine = range(self.start + self.rank, self.n_global, self.world_size)
        for n, k in enumerate(mine):
            if n % nw != wid:
                continue
            rng = np.random.default_rng([self.seed, self.epoch, k, 1]) if self.rotate else None
            rows = self.plan[k] if k < len(self.plan) else [np.zeros(0, np.int64)] * self.rows
            yield collate(split, rows, self.row_len, self.force_scale, rng, self.pos_scale)
