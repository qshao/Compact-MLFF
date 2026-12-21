import numpy as np
import pytest
import torch
from ion_model import graph
from polarization import Induction

from compact_mlff.physics import ionic_response, shared_ewald

from ..experts.test_experts import sample
from ..salts_v2 import ALPHA, MG
from .design import like
from .fit import MODES, setup


def test_symmetric_environment():
    a = sample()
    a.positions[1] = [2.8, 1.2, 0.0]
    # Use a distinct, nonoverlapping chloride for the short Mg pair.
    a.positions[2] = [0, 0, 2.1]
    f = like.features(graph(a, MG))
    assert f.shape == (2, 9) and f.max() > 0
    b = a[[1, 0, 3, 2, 5, 4]]
    b.positions[1] += b.cell[0]
    b.rotate(33, "x", rotate_cell=True)
    torch.testing.assert_close(like.features(graph(b, MG)), f)
    with pytest.raises(ValueError):
        like.validate(-f)


def test_like_force():
    a = sample()

    def energy():
        g = graph(a, MG)
        x = g[0].requires_grad_()
        w = torch.arange(18, dtype=x.dtype).reshape(2, 9) + 1
        return (like.features(g) * w).sum(), x

    e, x = energy()
    grad = torch.autograd.grad(e, x)[0]
    h = 1e-5
    a.positions[5, 0] += h
    plus = energy()[0].item()
    a.positions[5, 0] -= 2 * h
    assert grad.sum(0).norm() < 1e-9
    assert (plus - energy()[0].item()) / (2 * h) == pytest.approx(
        grad[5, 0].item(), abs=1e-8
    )


@pytest.mark.parametrize("side", [8.0, 14.0])
def test_shared_grid(side):
    from ..adaptive.model import direct_models

    a = sample()
    a.set_cell([[side, 0, 0], [0.4, side, 0], [-0.3, 0, side]])
    g = graph(a, MG)
    x, c, z, *_ = g
    x.requires_grad_()
    q = x.new_tensor(MG.charge)[z]
    alpha = x.new_tensor(ALPHA)[z]
    solver = Induction(c, limit=10)
    args = q, z, alpha, solver.k, solver.weights, solver.self_field
    cached = shared_ewald.ResponsePlan(c, *args)
    resp, recip = cached.evaluate(x)
    calc = direct_models()[0].coulomb
    formal = (
        ionic_response.COULOMB
        * (
            calc(q[:, None], c, x, z.new_empty((0, 2)), x.new_empty(0)) * q[:, None]
        ).sum()
    )
    baseline = ionic_response.Response(x, *args)
    for left, right in (
        (formal, recip),
        (baseline.solve(hardness=8.0)[0], resp.solve(hardness=8.0)[0]),
    ):
        torch.testing.assert_close(left, right, atol=1e-9, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(left, x)[0],
            torch.autograd.grad(right, x, retain_graph=True)[0],
            atol=1e-9,
            rtol=0,
        )
    with pytest.raises(ValueError):
        shared_ewald.SharedEwald(c, solver.k[1:])


@pytest.mark.parametrize("mode", MODES)
def test_design_matches_inference(mode):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 743))
    r = rng.normal(size=(2, 12))
    v = rng.normal(size=(2, 21))
    z, offset, width, active = setup(mode, x, r, v)
    w = np.abs(rng.normal(size=z.shape[-1]))
    n = 12 if MODES[mode][-1] else 3
    assert z.shape[-1] == 702 + width + 32 * MODES[mode][1]
    expected = x[:, :702] @ w[:702]
    expected += (r if n == 12 else r.reshape(2, 3, 4).sum(2)) @ w[702 : 702 + n]
    start = 702 + n
    amp = np.ones(3)
    amp[active] = 0.05 + w[start : start + len(active)]
    expected += v[:, :3] @ (amp - 1)
    start += len(active)
    for k in MODES[mode][0]:
        expected += v[:, 3 + 9 * k : 12 + 9 * k] @ w[start : start + 9]
        start += 9
    if MODES[mode][1]:
        expected += x[:, 711:] @ w[start:]
    np.testing.assert_allclose(z @ w - offset, expected)
