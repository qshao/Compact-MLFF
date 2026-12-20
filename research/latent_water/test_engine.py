"""Synthetic numerical and cache guards for the fixed-cell experiment."""

import pytest
import torch
from ase.build import molecule
from compact_mlff.latent import Config, LatentWater, graph

from accelerated import Engine


def sample():
    a = molecule("H2O")
    a.set_cell([[8.0, 0, 0], [0.1, 7.0, 0], [0.0, 0.5, 8.0]])
    a.pbc = True
    a.center()
    a.positions[0, 0] += 0.04
    return a


@pytest.mark.parametrize("rank,charge", [(0, True), (1, False), (2, True), (4, True)])
def test_gradient(rank, charge):
    torch.manual_seed(123)
    m = LatentWater(Config(rank=rank, electrostatic=charge))
    a = sample()
    g = graph(a, m.config)
    eng = Engine(m, g)
    e, f = eng.evaluate(g)
    ref, force, _ = m.predict(g)
    assert (ref - e).abs() < 1e-9 and (force - f).abs().max() < 1e-9
    for h in (1e-4, 1e-5):
        energies = []
        for s in (1, -1):
            b = a.copy()
            b.positions[1, 2] += s * h
            energies.append(eng.evaluate(graph(b, m.config))[0])
        assert abs((energies[0] - energies[1]) / (2 * h) + f[1, 2]) < 1e-6


def test_reject():
    m = LatentWater()
    a = sample()
    g = graph(a, m.config)
    eng = Engine(m, g)
    a.cell[0, 0] += 1
    with pytest.raises(ValueError):
        eng.evaluate(graph(a, m.config))
    with pytest.raises(ValueError):
        eng.evaluate((g[0], g[1], g[2].roll(1), *g[3:]))
    with pytest.raises(ValueError):
        Engine(m.float(), g)
