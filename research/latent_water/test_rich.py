import numpy as np
import pytest
import torch
from compact_mlff.latent import graph

from accelerated import Engine
from bond_fit import check
from decomposition import responses
from hybrid import HybridWater
from representation import Replay, from_training, priorities
from rich_water import AngularPowers, initialize, restore
from test_bonding import setup
from train_study import fit


def test_legendre():
    torch.manual_seed(1)
    u = torch.nn.functional.normalize(
        torch.randn(9, 3, dtype=torch.double), dim=1
    ).requires_grad_()
    z = torch.arange(10) % 2
    w = torch.rand(9, dtype=torch.double, requires_grad=True)
    actual = AngularPowers()(
        z, torch.zeros(9, dtype=torch.long), torch.arange(1, 10), u, w
    )
    expected = []
    for s in (0, 1):
        keep = z[1:] == s
        c = u[keep] @ u[keep].T
        a = w[keep]
        expected.extend(
            [
                a @ ((5 * c**3 - 3 * c) / 2) @ a,
                a @ ((35 * c**4 - 30 * c**2 + 3) / 8) @ a,
            ]
        )
    ref = torch.stack(expected)
    torch.testing.assert_close(actual[0], ref)
    assert actual[1:].count_nonzero() == 0
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (u, w)),
        torch.autograd.grad(ref.sum(), (u, w)),
    )


@pytest.mark.parametrize("kind", ["angular3_4", "rich"])
def test_rich(tmp_path, kind):
    torch.manual_seed(3)
    initial = tmp_path / "base.pt"
    base = HybridWater()
    torch.save({"capacity": "hybrid", "weights": base.state_dict()}, initial)
    m = initialize(kind, initial)
    _, atom = setup("angular")
    g = graph(atom, m.config)
    torch.testing.assert_close(m.predict(g)[:2], base.predict(g)[:2])
    with torch.no_grad():
        m.extra.weight.normal_(std=0.05)
    x, c, z, (i, j, s), _ = g
    row = (
        x,
        c,
        z,
        i,
        j,
        s,
        responses(m, g),
        x.new_zeros(()),
        x.new_zeros(x.shape),
        x.new_zeros(()),
        x.new_zeros(x.shape),
    )
    check(m, atom, row)
    energy, f, _ = m.predict(g)
    moved = atom[[2, 0, 1]]
    moved.positions[0] += moved.cell[0]
    moved.rotate(38, [1, 3, 2], rotate_cell=True)
    torch.testing.assert_close(m.predict(graph(moved, m.config))[0], energy)
    delta = 1e-5
    energies = []
    for sign in (1, -1):
        b = atom.copy()
        b.positions[1, 1] += sign * delta
        energies.append(m.predict(graph(b, m.config))[0])
    torch.testing.assert_close(
        f[1, 1], (energies[1] - energies[0]) / (2 * delta), atol=1e-7, rtol=1e-5
    )
    torch.testing.assert_close((energy, f), Engine(m, g).evaluate(g))
    fit(
        tmp_path,
        "joint",
        37123,
        {"train": [row], "valid": [row]},
        0.0,
        "cpu",
        1,
        capacity=kind,
        initial=initial,
        learning_rate=0.00024,
    )
    assert restore(tmp_path / "model.pt").model.extra.weight.norm() > 0
    if kind == "rich":
        recipe = from_training(
            initialize(kind, initial).requires_grad_(False),
            [row, row],
            ["a", "b"],
            ["a", "b"],
        )
        assert len(recipe.scores) == 2


def test_replay():
    ids = list(range(32))
    with pytest.raises(ValueError, match="training"):
        from_training(None, [None] * 32, ids, ids[::-1])
    replay = Replay(ids, np.arange(32))
    for epoch in range(4):
        order = replay.order(9, epoch, 4)
        visits = np.bincount(order, minlength=32)
        assert len(order) == 32 and visits.max() <= 2
        if epoch in (0, 3):
            assert visits.min() == 1
        else:
            assert sum(visits[24:] == 2) == 4 and sum(visits[:16] == 0) == 4
    assert replay.report(9, 4) == replay.report(9, 4)
    h = np.arange(32).reshape(32, 1, 1).astype(float)
    x = np.zeros_like(h)
    x[-1] = 5
    err = np.ones((32, 1))
    err[-1] = 2
    assert priorities(h, x, np.zeros_like(err), err).argmax() == 31


def test_local_topology():
    from compact_mlff.physics.water import infer_molecules

    from lammps_water import local_topology
    from test_engine import sample

    a = sample().repeat((2, 2, 1))
    a.positions[1] += a.cell[1]
    assert local_topology(a) == infer_molecules(a)
    a.positions[3] = a.positions[0] + [2.4, 0, 0]
    a.positions[1] = a.positions[0] + [1.2, 0, 0]
    with pytest.raises(ValueError, match="Ambiguous"):
        local_topology(a)
