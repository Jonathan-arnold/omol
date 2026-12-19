import numpy as np
import pytest
import torch

from omol.data.batching import PAD_MOL, PackedBatches, collate, plan_batches, random_rotations
from omol.data.convert import convert
from omol.data.packed import PackedSplit
from omol.model import ForceTransformer, ModelConfig, count_params, force_loss
from tests.test_convert import FakeSource


@pytest.fixture(scope="module")
def split_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("packed")
    convert("fake", p, workers=0, source=FakeSource(200, seed=3))
    return p


def test_plan_covers_every_molecule_once():
    rng = np.random.default_rng(0)
    natoms = rng.integers(2, 350, 5000)
    order = rng.permutation(5000)
    plan = plan_batches(natoms, order, rows=8, row_len=512)
    assert sorted(plan.mols.tolist()) == list(range(5000))
    for k in range(len(plan)):
        for row in plan[k]:
            assert natoms[row].sum() <= 512
    fill = natoms.sum() / (len(plan) * 8 * 512)
    assert fill > 0.9, fill


def test_rotations_are_proper():
    R = random_rotations(100, np.random.default_rng(0))
    np.testing.assert_allclose(R @ R.transpose(0, 2, 1), np.broadcast_to(np.eye(3), R.shape), atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(R), 1, atol=1e-10)


def test_collate_layout(split_path):
    split = PackedSplit(split_path)
    plan = plan_batches(split.natoms, np.arange(len(split)), rows=4, row_len=128)
    b = collate(split, plan[0], 128, split.force_rms, rng=None)
    first = plan[0][0][0]
    n = split.natoms[first]
    np.testing.assert_array_equal(b.atomic_numbers[0, :n].numpy(), split[first].atomic_numbers)
    np.testing.assert_allclose(b.forces[0, :n].numpy() * split.force_rms, split[first].forces, rtol=1e-5)
    np.testing.assert_allclose(b.positions[0, :n].numpy().mean(0), 0, atol=1e-5)
    c = collate(split, plan[0], 128, split.force_rms, rng=None, pos_scale=2.5)
    np.testing.assert_allclose(c.positions.numpy() * 2.5, b.positions.numpy(), rtol=1e-5, atol=1e-6)
    assert b.n_atoms == int((b.mol_id != PAD_MOL).sum())
    assert (b.atomic_numbers[b.mol_id == PAD_MOL] == 0).all()


def test_rotation_preserves_geometry(split_path):
    split = PackedSplit(split_path)
    plan = plan_batches(split.natoms, np.arange(len(split)), rows=4, row_len=128)
    a = collate(split, plan[0], 128, 1.0, rng=None)
    b = collate(split, plan[0], 128, 1.0, rng=np.random.default_rng(1))
    real = a.mol_id[0] == 0
    pa, pb = a.positions[0][real], b.positions[0][real]
    dist = lambda x: (x[:, None] - x[None]).norm(dim=-1)  # noqa: E731
    torch.testing.assert_close(dist(pa), dist(pb), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(a.forces[0][real].norm(dim=-1), b.forces[0][real].norm(dim=-1), atol=1e-4, rtol=1e-4)


def test_sharding_and_resume(split_path):
    full = list(PackedBatches(str(split_path), rows=2, row_len=128, world_size=1))
    r0 = list(PackedBatches(str(split_path), rows=2, row_len=128, rank=0, world_size=2))
    r1 = list(PackedBatches(str(split_path), rows=2, row_len=128, rank=1, world_size=2))
    assert len(r0) == len(r1)
    torch.testing.assert_close(r0[1].positions, full[2].positions)
    torch.testing.assert_close(r1[1].positions, full[3].positions)
    resumed = list(PackedBatches(str(split_path), rows=2, row_len=128, world_size=1, start=3))
    torch.testing.assert_close(resumed[0].positions, full[3].positions)


def _model(**kw):
    torch.manual_seed(0)
    m = ForceTransformer(ModelConfig(d_model=64, n_layers=2, head_dim=16, attn_impl="sdpa", **kw))
    torch.nn.init.normal_(m.head.weight, std=0.1)  # zero-init head would make outputs trivially 0
    return m.eval()


def test_molecules_do_not_interact(split_path):
    """Packing must not leak information between molecules sharing a row."""
    split = PackedSplit(split_path)
    plan = plan_batches(split.natoms, np.arange(len(split)), rows=1, row_len=128)
    row = plan[0][0]
    assert len(row) >= 2
    b = collate(split, plan[0], 128, 1.0, rng=None)
    model = _model()
    out = model(b.atomic_numbers, b.positions, b.charge, b.spin, b.mol_id)

    alone = collate(split, [row[:1]], 128, 1.0, rng=None)
    out1 = model(alone.atomic_numbers, alone.positions, alone.charge, alone.spin, alone.mol_id)
    n = split.natoms[row[0]]
    torch.testing.assert_close(out[0, :n], out1[0, :n], atol=1e-5, rtol=1e-4)


def test_permutation_equivariant():
    model = _model()
    L = 20
    z = torch.randint(1, 50, (1, L))
    pos = torch.randn(1, L, 3)
    q = torch.full((1, L), 16)
    s = torch.ones(1, L, dtype=torch.long)
    mid = torch.zeros(1, L, dtype=torch.long)
    perm = torch.randperm(L)
    out = model(z, pos, q, s, mid)
    outp = model(z[:, perm], pos[:, perm], q, s, mid)
    torch.testing.assert_close(out[:, perm], outp, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention path tested on GPU")
def test_flex_matches_sdpa():
    torch.manual_seed(0)
    cfg = dict(d_model=128, n_layers=2, head_dim=32)
    a = ForceTransformer(ModelConfig(attn_impl="sdpa", **cfg)).cuda().eval()
    b = ForceTransformer(ModelConfig(attn_impl="flex", **cfg)).cuda().eval()
    b.load_state_dict(a.state_dict())
    torch.nn.init.normal_(a.head.weight, std=0.1)
    b.head.weight.data.copy_(a.head.weight.data)
    B, L = 4, 512
    mid = torch.sort(torch.randint(0, 20, (B, L), device="cuda"), dim=1).values
    mid[:, -30:] = PAD_MOL
    z = torch.randint(1, 50, (B, L), device="cuda")
    pos = torch.randn(B, L, 3, device="cuda")
    q = torch.full((B, L), 16, device="cuda")
    s = torch.ones(B, L, dtype=torch.long, device="cuda")
    torch.testing.assert_close(a(z, pos, q, s, mid), b(z, pos, q, s, mid), atol=1e-4, rtol=1e-3)


def test_loss_and_backward(split_path):
    split = PackedSplit(split_path)
    plan = plan_batches(split.natoms, np.arange(len(split)), rows=2, row_len=128)
    b = collate(split, plan[0], 128, split.force_rms, rng=np.random.default_rng(0))
    model = _model(checkpoint=True).train()
    loss = force_loss(model(b.atomic_numbers, b.positions, b.charge, b.spin, b.mol_id), b.forces, b.mol_id, b.n_atoms)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert count_params(model) < count_params(model, non_embedding=False)


def test_position_embedding_runs_in_fp32_under_autocast():
    cfg = ModelConfig(d_model=64, n_layers=1, head_dim=32, attn_impl="sdpa")
    model = ForceTransformer(cfg)
    seen = {}
    model.pos.register_forward_hook(lambda m, i, o: seen.update(dtype=o.dtype))
    B, L = 1, 8
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model(torch.ones(B, L, dtype=torch.long), torch.randn(B, L, 3) * 10, torch.full((B, L), 16),
              torch.ones(B, L, dtype=torch.long), torch.zeros(B, L, dtype=torch.long))
    assert seen["dtype"] == torch.float32


def test_nearest_neighbor_stays_in_molecule():
    from omol.model import nearest_neighbor

    # Molecule 0: atoms at x = 0, 1, 3. Molecule 1: one atom, right next to atom 0. Then padding.
    pos = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [3, 0, 0], [0.1, 0, 0], [0, 0, 0], [0, 0, 0]]])
    idx, has = nearest_neighbor(pos, torch.tensor([[0, 0, 0, 1, -1, -1]]))
    assert idx[0, :3].tolist() == [1, 0, 1]
    assert has[0].tolist() == [True, True, True, False, False, False]


def test_neighbor_gives_geometry_without_attention():
    """With attention silenced, an atom's output depends on its neighbor only if model.neighbor is on."""
    pos = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [3, 0, 0]]])
    moved = pos.clone()
    moved[0, 1, 1] += 0.3  # move atom 0's nearest neighbor
    z, zero, mol = torch.tensor([[6, 1, 8]]), torch.zeros(1, 3, dtype=torch.long), torch.zeros(1, 3, dtype=torch.long)
    for neighbor in (False, True):
        torch.manual_seed(0)
        m = ForceTransformer(ModelConfig(d_model=64, n_layers=2, head_dim=32, attn_impl="sdpa", neighbor=neighbor))
        torch.nn.init.normal_(m.head.weight)
        for b in m.blocks:
            torch.nn.init.zeros_(b.attn.out.weight)
        a, b = (m(z, p, zero, zero, mol)[0, 0] for p in (pos, moved))
        assert torch.equal(a, b) != neighbor
        assert sum(p.numel() for p in m.lookup_tables()) == sum(
            p.numel() for n, p in m.named_parameters() if n.split(".")[0] in ("elem", "charge", "spin", "nbr_elem"))
