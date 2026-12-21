import numpy as np
import pytest
import torch
from ion_model import graph

from compact_mlff.physics import repulsion as radial

from ..experts.test_experts import sample
from .design import MG
from .fit import solve


@pytest.mark.parametrize("mode", radial.WIDTH)
def test_shape(mode):
    r = torch.linspace(1.2, 3, 100, dtype=torch.double, requires_grad=True)
    high = r.new_full(r.shape, 0.35)
    w = r.new_tensor(list(range(1, radial.WIDTH[mode] + 1)))
    e = radial.basis(r, high, 1 - high, mode) @ w
    f = -torch.autograd.grad(e, r, create_graph=True)[0]
    curvature = -torch.autograd.grad(f.sum(), r)[0]
    assert e > 0 and f.min() >= 0 and curvature.min() >= 0 and f.diff().max() <= 0
    assert torch.all(f[r >= 2.6] == 0)
    assert torch.all(curvature[r >= 2.6] == 0)
    radial.validate(w, mode)
    for bad in [-w, w[:1], w * float("nan")]:
        with pytest.raises(ValueError):
            radial.validate(bad, mode)


def test_reduction_and_periodicity():
    a = sample()
    g = graph(a, MG)
    args = radial.edges(g)
    pair = radial.basis(*args, "pair")
    env = radial.basis(*args, "environment")
    torch.testing.assert_close(pair, env.view(3, 4).sum(1))
    a.positions[2] += a.cell[1]
    a = a[[1, 2, 0, 4, 5, 3]]
    a.rotate(42, "x", rotate_cell=True)
    torch.testing.assert_close(
        radial.basis(*radial.edges(graph(a, MG)), "environment"), env
    )


def test_force_on_third_ion():
    a = sample()
    # Third Cl in switching region around a Mg with another compressed contact.
    a.positions[5] = [-2.4, 0, 0]
    a.positions[4] = [0, 0, 2.4]

    def energy():
        g = graph(a, MG)
        x = g[0].requires_grad_()
        return radial.energy(g, torch.arange(12, dtype=torch.double), "environment"), x

    e, x = energy()
    grad = torch.autograd.grad(e, x)[0]
    assert grad.sum(0).norm() < 1e-10 and abs(grad[3, 1]) > 1e-6
    a.positions[3, 1] += 1e-5
    plus = energy()[0].item()
    a.positions[3, 1] -= 2e-5
    assert (plus - energy()[0].item()) / 2e-5 == pytest.approx(
        grad[3, 1].item(), abs=1e-8
    )


def test_nonnegative_refit():
    rng = np.random.default_rng(389)
    x = rng.normal(size=(8, 10, 705))
    y = -x[:, :, 702]
    P = np.zeros((1, 705))
    P[0, 0] = 1.0
    w, _ = solve(x, y, P, np.zeros(1), 3, 1e-4)
    assert w[0] >= 0.25 - 1e-8
    assert w[702:].min() >= 0
