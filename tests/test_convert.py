import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from omol.data.convert import convert
from omol.data.packed import PackedSplit


class FakeSource:
    """Stands in for fairchem's AseDBDataset: __len__ + get_atoms(i)."""

    def __init__(self, n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.mols = []
        for _ in range(n):
            k = int(rng.integers(2, 40))
            atoms = Atoms(numbers=rng.integers(1, 84, k), positions=rng.normal(size=(k, 3)) * 3)
            atoms.calc = SinglePointCalculator(atoms, energy=float(rng.normal()), forces=rng.normal(size=(k, 3)))
            atoms.info["charge"] = int(rng.integers(-3, 4))
            atoms.info["spin"] = int(rng.integers(1, 5))
            self.mols.append(atoms)

    def __len__(self):
        return len(self.mols)

    def get_atoms(self, i):
        return self.mols[i]


@pytest.mark.parametrize("chunk_size", [7, 1000])
def test_roundtrip(tmp_path, chunk_size):
    src = FakeSource(53)
    meta = convert("fake", tmp_path, workers=0, chunk_size=chunk_size, source=src)
    ds = PackedSplit(tmp_path)

    assert len(ds) == 53
    assert not (tmp_path / "_chunks").exists()
    assert meta["stats"]["n_atoms"] == sum(len(a) for a in src.mols)
    for i, atoms in enumerate(src.mols):
        m = ds[i]
        np.testing.assert_array_equal(m.atomic_numbers, atoms.get_atomic_numbers())
        np.testing.assert_allclose(m.positions, atoms.get_positions(), rtol=1e-6)
        np.testing.assert_allclose(m.forces, atoms.get_forces(), rtol=1e-6)
        assert m.charge == atoms.info["charge"] and m.spin == atoms.info["spin"]

    all_f = np.concatenate([a.get_forces() for a in src.mols])
    assert ds.force_rms == pytest.approx(np.sqrt((all_f**2).mean()), rel=1e-5)
    assert ds.atomic_numbers.dtype == np.uint8 and ds.forces.dtype == np.float32


def test_missing_info_key_is_loud(tmp_path):
    src = FakeSource(3)
    del src.mols[1].info["spin"]
    with pytest.raises(KeyError, match="spin"):
        convert("fake", tmp_path, workers=0, source=src)


def test_val_uses_train_normalization(tmp_path):
    convert("fake", tmp_path / "train", workers=0, source=FakeSource(20, seed=1))
    meta = convert("fake", tmp_path / "val", workers=0, source=FakeSource(10, seed=2), stats_from=tmp_path / "train")
    train = PackedSplit(tmp_path / "train")
    assert meta["normalization"]["force_rms"] == train.force_rms


def test_resolve_src_finds_nested_dir(tmp_path):
    from omol.data.convert import resolve_src

    nested = tmp_path / "train_4M" / "train_4M"
    nested.mkdir(parents=True)
    (nested / "data0000.aselmdb").touch()
    assert resolve_src(tmp_path / "train_4M") == nested
    assert resolve_src(nested) == nested
    with pytest.raises(FileNotFoundError):
        resolve_src(tmp_path / "train_4M" / "nothing_here")


def _centered_rms(mols):
    p = np.concatenate([a.get_positions() - a.get_positions().mean(0) for a in mols])
    return np.sqrt((p**2).mean())


def test_pos_rms_is_molecule_centered(tmp_path):
    src = FakeSource(40, seed=3)
    for a in src.mols:  # shift each molecule far from the origin; centering must remove it
        f = a.get_forces()
        a.positions += np.random.default_rng(len(a)).normal(size=3) * 100
        a.calc = SinglePointCalculator(a, forces=f)
    convert("fake", tmp_path, workers=0, chunk_size=7, source=src)
    assert PackedSplit(tmp_path).pos_rms == pytest.approx(_centered_rms(src.mols), rel=1e-5)


class ExplodingSource(FakeSource):
    def get_atoms(self, i):
        raise AssertionError("raw data read on a rerun")


def test_rerun_adds_missing_stats_without_reconverting(tmp_path):
    import json

    train_src = FakeSource(30, seed=1)
    convert("fake", tmp_path / "train", workers=0, source=train_src)
    convert("fake", tmp_path / "val", workers=0, source=FakeSource(10, seed=2), stats_from=tmp_path / "train")
    # Simulate splits converted before pos_rms existed.
    for split in ("train", "val"):
        p = tmp_path / split / "meta.json"
        meta = json.loads(p.read_text())
        meta["stats"].pop("pos_rms"), meta["stats"].pop("pos_max_radius"), meta["normalization"].pop("pos_rms")
        p.write_text(json.dumps(meta))
    with pytest.raises(KeyError, match="pos_rms"):
        PackedSplit(tmp_path / "train").pos_rms

    convert("fake", tmp_path / "train", workers=0, source=ExplodingSource(1))
    convert("fake", tmp_path / "val", workers=0, source=ExplodingSource(1), stats_from=tmp_path / "train")
    train, val = PackedSplit(tmp_path / "train"), PackedSplit(tmp_path / "val")
    assert train.pos_rms == pytest.approx(_centered_rms(train_src.mols), rel=1e-5)
    assert val.pos_rms == train.pos_rms and val.force_rms == train.force_rms
