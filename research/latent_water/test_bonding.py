"""Synthetic periodic H/O tests for continuous bond switching."""

import pytest
import torch
from ase.build import molecule
from compact_mlff.latent import graph
from compact_mlff.latent.model import distances

from accelerated import Engine
from bonding import VARIANTS, BondWater


def setup(kind):
    torch.manual_seed(17)
    model = BondWater(kind)
    a = molecule("H2O")
    a.set_cell([8.2] * 3)
    a.center()
    a.pbc = True
    a.positions[1, 1] += 0.34
    return model, a


def energy(model, a):
    x, c, z, edges, _ = graph(a, model.config)
    x = x.requires_grad_()
    e = model.bonds(z, *distances(x, c, edges))
    return e.detach(), -torch.autograd.grad(e, x)[0]


@pytest.mark.parametrize("kind", VARIANTS)
def test_symmetry_and_gradient(kind):
    m, a = setup(kind)
    e, f = energy(m, a)
    assert f.sum(0).norm() < 1.0e-10
    b = a[[1, 2, 0]]
    b.rotate(31, "x", rotate_cell=True)
    b.positions[0] += b.cell[2]
    assert abs(energy(m, b)[0] - e) < 1.0e-10
    h = 1.0e-5
    for r in [0.0, 0.21, 0.73, 1.28]:
        b = a.copy()
        b.positions[1, 1] += r
        force = energy(m, b)[1][1, 1]
        b.positions[1, 1] += h
        plus = energy(m, b)[0]
        b.positions[1, 1] -= 2 * h
        minus = energy(m, b)[0]
        assert abs(force + (plus - minus) / (2 * h)) < 1.0e-6
    g = graph(a, m.config)
    fast = Engine(m, g).evaluate(g)
    direct = m.predict(g)
    torch.testing.assert_close(fast[0], direct[0])
    torch.testing.assert_close(fast[1], direct[1])


@pytest.mark.parametrize("kind", VARIANTS)
def test_dissociated(kind):
    model, a = setup(kind)
    a.positions[1] = a.positions[0] + [3.0, 0.0, 0.0]
    assert energy(model, a)[1][1].norm() < 1.0e-10


def test_angular_moments_match_explicit_triplets():
    from itertools import combinations
    from math import cos, radians

    from bonding import switch

    angular, atoms = setup("angular")
    order, _ = setup("order")
    atoms += atoms.copy()
    atoms.positions[3:] += [3.4, 0, 0]
    atoms.positions[-1] = atoms.positions[0] + [1.24, 0.0, 0.0]
    g = graph(atoms, angular.config)
    x, cell, z, edges, _ = g
    x = x.requires_grad_()
    args = distances(x, cell, edges)
    actual = angular.bonds(z, *args) - order.bonds(z, *args)
    v = x[[1, 2, 5]] - x[0]
    r = v.norm(dim=1)
    w = switch(r, 1.05, 1.55)
    u = v / r[:, None]
    expected = sum(
        2 * w[i] * w[j] * (u[i].dot(u[j]) - cos(radians(104.5))) ** 2
        for i, j in combinations(range(3), 2)
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0]
    )
