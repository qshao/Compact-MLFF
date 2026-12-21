import numpy as np
import pytest
import torch
from ase import Atoms
from ion_model import graph

from compact_mlff.physics import ionic_experts as ex

from ..salts_v2 import MG
from .cache import inputs


def sample():
    return Atoms(
        "Mg2Cl4",
        positions=[
            [0, 0, 0],
            [4, 2, 0],
            [2.3, 0, 0],
            [0, 2.9, 0],
            [4, 2, 2.1],
            [5, 0, 1],
        ],
        cell=[14] * 3,
        pbc=True,
    )


@pytest.mark.parametrize("mode", ex.MODES)
def test_stationary_force(mode):
    a = sample()

    def energy():
        g, base = inputs(a)
        e, f, q, _, res = ex.branches(g, base, mode)
        assert res < 1e-10
        for z in (0, 1):
            assert q[g[2] == z].sum().abs() < 1e-10
        return e + f.sum() * 1e-4, g[0]

    e, x = energy()
    d = torch.autograd.grad(e, x)[0]
    assert d.sum(0).norm() < 1e-9
    h = 1e-5
    a.positions[2, 0] += h
    plus = energy()[0].item()
    a.positions[2, 0] -= 2 * h
    assert (plus - energy()[0].item()) / (2 * h) == pytest.approx(
        d[2, 0].item(), abs=1e-7
    )


def test_invariant_features():
    a = sample()
    original = ex.environments(graph(a, MG))
    order = np.array([1, 0, 3, 4, 5, 2])
    a = a[order]
    a.rotate(37, "x", rotate_cell=True)
    a.positions[2] += a.cell[0]
    for i, (v, w) in enumerate(
        zip(original, ex.environments(graph(a, MG)), strict=True)
    ):
        torch.testing.assert_close(v[order] if i < 2 else v, w)


def test_smooth_edges():
    for lo, hi in [(2.05, 2.65), (2.6, 3.6)]:
        r = torch.tensor([lo, hi], dtype=torch.double, requires_grad=True)
        w = ex.cutoff(r, lo, hi)
        d = torch.autograd.grad(w.sum(), r, create_graph=True)[0]
        dd = torch.autograd.grad(d.sum(), r)[0]
        assert w.tolist() == [1.0, 0.0]
        assert d.norm() + dd.norm() < 1e-10
