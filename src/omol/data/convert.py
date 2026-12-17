"""Convert an OMol25 split (.aselmdb files) into packed, memory-mappable arrays.

Output layout (one directory per split):

    atomic_numbers.npy  uint8    [N_atoms]
    positions.npy       float32  [N_atoms, 3]   Angstrom
    forces.npy          float32  [N_atoms, 3]   eV/Angstrom
    offsets.npy         int64    [N_mols + 1]   molecule i = atoms offsets[i]:offsets[i+1]
    charge.npy          int8     [N_mols]       total charge
    spin.npy            int8     [N_mols]       spin multiplicity
    meta.json                                   counts, stats, provenance

Conversion runs in two phases so it parallelizes and can resume:
  1. workers each convert a contiguous index range into a chunk .npz in <out>/_chunks
  2. chunks are concatenated into the final arrays, then stats are computed

Rerunning on a finished split skips the conversion and only adds stats missing from
meta.json (e.g. pos_rms, added after the first conversions).

Usage (on the cluster, see scripts/<cluster>/convert.sbatch):

    python -m omol.data.convert --src $DATA/raw/<split dir> --out $DATA/packed/train_4M --workers 32
    python -m omol.data.convert --src $DATA/raw/<val dir>   --out $DATA/packed/val --workers 32 \
        --stats-from $DATA/packed/train_4M
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Protocol

import numpy as np

CHARGE_KEY = "charge"
SPIN_KEY = "spin"
CHUNK_SIZE = 50_000  # molecules per chunk

ATOM_ARRAYS = {"atomic_numbers": np.uint8, "positions": np.float32, "forces": np.float32}
MOL_ARRAYS = {"charge": np.int8, "spin": np.int8}


class AtomsSource(Protocol):
    def __len__(self) -> int: ...
    def get_atoms(self, idx: int): ...


def resolve_src(src: str | Path) -> Path:
    """Find the directory holding the .aselmdb files under src (tarballs may add a subfolder)."""
    src = Path(src)
    if src.is_file() or any(src.glob("*.aselmdb")):
        return src
    dirs = sorted({p.parent for p in src.rglob("*.aselmdb")})
    if len(dirs) == 1:
        return dirs[0]
    if not dirs:
        raise FileNotFoundError(f"no .aselmdb files under {src} (has the download finished extracting?)")
    raise ValueError(f".aselmdb files in several directories under {src}; pass one explicitly: {dirs}")


def open_source(src: str | Path) -> AtomsSource:
    """Open a directory (or single file) of .aselmdb files via fairchem."""
    from fairchem.core.datasets import AseDBDataset

    return AseDBDataset({"src": str(resolve_src(src))})


# ---------------------------------------------------------------- phase 1


def convert_range(source: AtomsSource, start: int, stop: int) -> dict[str, np.ndarray]:
    """Read molecules [start, stop) from source into flat arrays."""
    zs, pos, frc, natoms, charge, spin = [], [], [], [], [], []
    for i in range(start, stop):
        atoms = source.get_atoms(i)
        z = atoms.get_atomic_numbers()
        f = atoms.get_forces()
        if f.shape != (len(z), 3):
            raise ValueError(f"molecule {i}: forces shape {f.shape} for {len(z)} atoms")
        try:
            q, s = atoms.info[CHARGE_KEY], atoms.info[SPIN_KEY]
        except KeyError as e:
            raise KeyError(f"molecule {i}: atoms.info missing {e}; keys are {sorted(atoms.info)}") from None
        zs.append(z)
        pos.append(atoms.get_positions())
        frc.append(f)
        natoms.append(len(z))
        charge.append(q)
        spin.append(s)

    out = {
        "atomic_numbers": np.concatenate(zs),
        "positions": np.concatenate(pos),
        "forces": np.concatenate(frc),
        "natoms": np.asarray(natoms, dtype=np.int64),
        "charge": np.asarray(charge),
        "spin": np.asarray(spin),
    }
    # Check ranges before narrowing dtypes so nothing wraps silently.
    for key, dtype in {**ATOM_ARRAYS, **MOL_ARRAYS}.items():
        a = out[key]
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            if a.min() < info.min or a.max() > info.max:
                raise ValueError(f"{key} out of range for {dtype.__name__}: [{a.min()}, {a.max()}]")
        out[key] = a.astype(dtype)
    if not np.isfinite(out["forces"]).all() or not np.isfinite(out["positions"]).all():
        raise ValueError(f"non-finite positions/forces in molecules [{start}, {stop})")
    return out


def _chunk_path(chunk_dir: Path, k: int) -> Path:
    return chunk_dir / f"chunk_{k:06d}.npz"


_WORKER_SOURCE: AtomsSource | None = None


def _worker_init(src: str) -> None:
    global _WORKER_SOURCE
    _WORKER_SOURCE = open_source(src)


def _worker_convert(k: int, start: int, stop: int, chunk_dir: str) -> int:
    arrays = convert_range(_WORKER_SOURCE, start, stop)
    final = _chunk_path(Path(chunk_dir), k)
    tmp = final.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, final)  # atomic: a chunk file exists only if complete
    return k


def write_chunks(src: str | Path, n_mols: int, chunk_dir: Path, workers: int, chunk_size: int = CHUNK_SIZE) -> int:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(k, s, min(s + chunk_size, n_mols)) for k, s in enumerate(range(0, n_mols, chunk_size))]
    todo = [r for r in ranges if not _chunk_path(chunk_dir, r[0]).exists()]
    print(f"{len(ranges)} chunks, {len(ranges) - len(todo)} already done, {len(todo)} to convert")

    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(str(src),)) as ex:
        futures = [ex.submit(_worker_convert, k, s, e, str(chunk_dir)) for k, s, e in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            fut.result()
            if n % 10 == 0 or n == len(todo):
                rate = n / (time.time() - t0)
                print(f"  {n}/{len(todo)} chunks  ({rate:.2f} chunks/s, eta {(len(todo) - n) / rate / 60:.1f} min)")
    return len(ranges)


# ---------------------------------------------------------------- phase 2


def assemble(chunk_dir: Path, n_chunks: int, out: Path) -> None:
    """Concatenate chunk files into the final memmapped arrays."""
    paths = [_chunk_path(chunk_dir, k) for k in range(n_chunks)]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} chunks missing, e.g. {missing[0]}")

    natoms = np.concatenate([np.load(p)["natoms"] for p in paths])
    offsets = np.zeros(len(natoms) + 1, dtype=np.int64)
    np.cumsum(natoms, out=offsets[1:])
    n_atoms, n_mols = int(offsets[-1]), len(natoms)
    print(f"assembling {n_mols:,} molecules, {n_atoms:,} atoms")

    mm = {}
    for key, dtype in ATOM_ARRAYS.items():
        shape = (n_atoms,) if key == "atomic_numbers" else (n_atoms, 3)
        mm[key] = np.lib.format.open_memmap(out / f"{key}.npy", mode="w+", dtype=dtype, shape=shape)
    for key, dtype in MOL_ARRAYS.items():
        mm[key] = np.lib.format.open_memmap(out / f"{key}.npy", mode="w+", dtype=dtype, shape=(n_mols,))

    a0 = m0 = 0
    for p in paths:
        with np.load(p) as c:
            na, nm = len(c["atomic_numbers"]), len(c["natoms"])
            for key in ATOM_ARRAYS:
                mm[key][a0 : a0 + na] = c[key]
            for key in MOL_ARRAYS:
                mm[key][m0 : m0 + nm] = c[key]
        a0, m0 = a0 + na, m0 + nm
    assert (a0, m0) == (n_atoms, n_mols)
    for a in mm.values():
        a.flush()
    np.save(out / "offsets.npy", offsets)


def position_stats(out: Path, block_mols: int = 200_000) -> dict:
    """RMS of molecule-centered coordinates, per component (Angstrom). Streams whole molecules."""
    pos = np.load(out / "positions.npy", mmap_mode="r")
    offsets = np.load(out / "offsets.npy")
    n_mols = len(offsets) - 1
    sum_sq = 0.0
    max_r = 0.0
    for m0 in range(0, n_mols, block_mols):
        m1 = min(m0 + block_mols, n_mols)
        a0, a1 = int(offsets[m0]), int(offsets[m1])
        p = np.asarray(pos[a0:a1], dtype=np.float64)
        starts = offsets[m0:m1] - a0
        counts = np.diff(offsets[m0 : m1 + 1])
        mean = np.add.reduceat(p, starts, axis=0) / counts[:, None]
        p -= np.repeat(mean, counts, axis=0)
        sq = (p * p).sum(1)
        sum_sq += float(sq.sum())
        max_r = max(max_r, float(np.sqrt(sq.max())))
    n_atoms = int(offsets[-1])
    return {"pos_rms": float(np.sqrt(sum_sq / (3 * n_atoms))), "pos_max_radius": max_r}


def compute_stats(out: Path, block: int = 10_000_000) -> dict:
    """Force normalization stats and dataset summaries, streamed in blocks."""
    z = np.load(out / "atomic_numbers.npy", mmap_mode="r")
    f = np.load(out / "forces.npy", mmap_mode="r")
    offsets = np.load(out / "offsets.npy")
    natoms = np.diff(offsets)

    sum_f = np.zeros(3)
    sum_f2 = 0.0
    max_abs = 0.0
    z_counts = np.zeros(256, dtype=np.int64)
    for s in range(0, len(z), block):
        fb = np.asarray(f[s : s + block], dtype=np.float64)
        sum_f += fb.sum(0)
        sum_f2 += float((fb * fb).sum())
        max_abs = max(max_abs, float(np.abs(fb).max()))
        z_counts += np.bincount(z[s : s + block], minlength=256)

    n = len(z)
    charge = np.load(out / "charge.npy")
    spin = np.load(out / "spin.npy")
    return {
        "n_molecules": int(len(natoms)),
        "n_atoms": int(n),
        "natoms": {
            "min": int(natoms.min()),
            "max": int(natoms.max()),
            "mean": float(natoms.mean()),
            "p50": float(np.percentile(natoms, 50)),
            "p99": float(np.percentile(natoms, 99)),
        },
        "force_mean": (sum_f / n).tolist(),
        "force_rms": float(np.sqrt(sum_f2 / (3 * n))),  # per-component RMS, eV/A
        "force_max_abs": max_abs,
        **position_stats(out),
        "element_counts": {int(k): int(v) for k, v in enumerate(z_counts) if v},
        "charge_values": {int(k): int(v) for k, v in zip(*np.unique(charge, return_counts=True))},
        "spin_values": {int(k): int(v) for k, v in zip(*np.unique(spin, return_counts=True))},
    }


def convert(
    src: str | Path,
    out: Path,
    workers: int,
    stats_from: Path | None = None,
    keep_chunks: bool = False,
    chunk_size: int = CHUNK_SIZE,
    source: AtomsSource | None = None,
) -> dict:
    """Full pipeline. `source` overrides open_source (tests); it forces workers=0.

    If `out` already holds a finished conversion (meta.json is written last), the raw data is
    not read again; only stats missing from meta.json are computed and added.
    """
    if (out / "meta.json").exists():
        return update_stats(out, stats_from)
    out.mkdir(parents=True, exist_ok=True)
    chunk_dir = out / "_chunks"

    if source is not None:  # in-process path, used by tests
        chunk_dir.mkdir(exist_ok=True)
        n_chunks = 0
        for k, s in enumerate(range(0, len(source), chunk_size)):
            np.savez(_chunk_path(chunk_dir, k), **convert_range(source, s, min(s + chunk_size, len(source))))
            n_chunks += 1
        n_mols = len(source)
    else:
        src = resolve_src(src)
        n_mols = len(open_source(src))
        print(f"{src}: {n_mols:,} molecules")
        n_chunks = write_chunks(src, n_mols, chunk_dir, workers, chunk_size)

    assemble(chunk_dir, n_chunks, out)
    stats = compute_stats(out)
    meta = {
        "format_version": 1,
        "source": str(src),
        "charge_key": CHARGE_KEY,
        "spin_key": SPIN_KEY,
        "units": {"positions": "Angstrom", "forces": "eV/Angstrom"},
        "dtypes": {k: np.dtype(v).name for k, v in {**ATOM_ARRAYS, **MOL_ARRAYS, "offsets": np.int64}.items()},
        "stats": stats,
    }
    meta["normalization"] = normalization(stats, stats_from)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    if not keep_chunks:
        shutil.rmtree(chunk_dir)
    print(json.dumps({k: stats[k] for k in ("n_molecules", "n_atoms", "natoms", "force_rms", "pos_rms")}, indent=2))
    return meta


NORM_KEYS = ("force_rms", "pos_rms")


def normalization(stats: dict, stats_from: Path | None) -> dict:
    """Normalization constants. They must come from the training split; record which one."""
    if stats_from is None:
        return {"from": "self", **{k: stats[k] for k in NORM_KEYS}}
    train_stats = json.loads((stats_from / "meta.json").read_text())["stats"]
    missing = [k for k in NORM_KEYS if k not in train_stats]
    if missing:
        raise KeyError(f"{stats_from}/meta.json lacks {missing}; rerun the conversion on the training split first")
    return {"from": str(stats_from), **{k: train_stats[k] for k in NORM_KEYS}}


def update_stats(out: Path, stats_from: Path | None = None) -> dict:
    """Add stats introduced after a split was converted, without reading the raw data again."""
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text())
    if "pos_rms" not in meta["stats"]:
        print(f"{out}: already converted; computing coordinate stats")
        meta["stats"].update(position_stats(out))
    else:
        print(f"{out}: already converted, stats up to date")
    meta["normalization"] = normalization(meta["stats"], stats_from)
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, meta_path)
    print(json.dumps(meta["normalization"], indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="directory of .aselmdb files (or a single file)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--stats-from", type=Path, help="take force normalization from this (training) split")
    ap.add_argument("--keep-chunks", action="store_true")
    args = ap.parse_args()
    convert(args.src, args.out, args.workers, args.stats_from, args.keep_chunks, args.chunk_size)


if __name__ == "__main__":
    main()
