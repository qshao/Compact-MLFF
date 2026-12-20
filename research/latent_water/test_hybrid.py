import pytest
import torch
from compact_mlff.latent import graph

from accelerated import Engine
from bond_fit import check
from decomposition import responses
from hybrid import HybridWater, restore
from replay_bench import compare_outputs
from test_bonding import setup
from train_study import fit


def test_hybrid_invariance_and_training(tmp_path):
    _, atom = setup("angular")
    m = HybridWater()
    assert 20_000 <= sum(p.numel() for p in m.parameters()) <= 60_000
    with torch.no_grad():
        m.energy.logits.weight.normal_(std=0.1)
    g = graph(atom, m.config)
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
        capacity="hybrid",
    )
    model = restore(tmp_path / "model.pt").model
    assert model.energy.logits.weight.norm() > 0


def test_benchmark_rejects_stale_and_nan():
    value = torch.zeros(1)
    for other in (torch.ones(1), torch.tensor([float("nan")])):
        with pytest.raises(ValueError):
            compare_outputs((value, other), (value, value))
