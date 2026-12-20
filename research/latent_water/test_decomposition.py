"""Synthetic checks on the fixed-frame derivative and guided objective."""

import pytest
import torch
from ase.build import molecule
from compact_mlff.latent import Config, LatentWater, graph
from decomposition import responses, parity
from train_study import residuals


def fixture():
    torch.manual_seed(17)
    a = molecule("H2O")
    a.set_cell([[7, 0, 0], [0.1, 7.2, 0], [0, 0.2, 6.9]])
    a.center()
    a.pbc = True
    model = LatentWater(Config(width=16, rank=1, repulsion=False))
    g = graph(a, model.config)
    return model, g, responses(model, g)


def test_derivative():
    m, g, r = fixture()
    parity(m, g, r)
    with pytest.raises(ValueError):
        parity(m, g, r * 1.1)


def test_auxiliary():
    m, g, r = fixture()
    x, c, z, (i, j, s), _ = g
    row = (
        x,
        c,
        z,
        i,
        j,
        s,
        r,
        x.new_tensor(1.0),
        x.new_ones(x.shape),
        x.new_tensor(2.0),
        x.new_zeros(x.shape),
    )
    total = residuals(m, row, True, False)
    guided = residuals(m, row, True, True)
    for actual, expected in zip(guided[:2], total):
        torch.testing.assert_close(actual, expected)
    e, f, _ = m.predict(g, component="dispersion")
    torch.testing.assert_close(guided[2], (e - 2) / len(x))
    torch.testing.assert_close(guided[3], f)
    (guided[2].square() + guided[3].square().mean()).backward()
    assert m.dispersion.weight.grad.norm() > 0
    assert m.charge.weight.grad is None
