"""Small numerical regression cases, independent of QE and the large fitted archive."""

import numpy as np
import pytest
import torch

from . import mesh, observables
from .mesh_testbed import exact


@pytest.mark.parametrize("order", [4, 8, 10, 12])
def test_splines(order):
    t = torch.tensor(
        [0.0, 0.25, 0.77, 0.9999999], dtype=torch.double, requires_grad=True
    )
    b, d = mesh.spline(t, order)
    torch.testing.assert_close(b.sum(1), torch.ones_like(t))
    assert b.min() >= 0
    torch.testing.assert_close(d.sum(1), torch.zeros_like(t))
    w = torch.arange(order, dtype=t.dtype).square()
    torch.testing.assert_close(torch.autograd.grad((b @ w).sum(), t)[0], d @ w)


def test_mesh():
    c = torch.eye(3, dtype=torch.double) * 14.6773
    x = c.new_tensor(
        [
            [0.01, 3.0, 8.8],
            [2.3, 2.0, 8.7],
            [12.9, 4.2, 7.5],
            [6.0, 4.1, 3.0],
            [3.9, 4.0, 2.0],
            [8.3, 4.0, 3.3],
        ]
    ).requires_grad_()
    z = torch.tensor([0, 1, 1, 0, 1, 1])
    from ..revisit.model import ALPHA, MG

    q = c.new_tensor(MG.charge)[z]
    alpha = c.new_tensor(ALPHA)[z]
    damp = 0.03 * (x[:, 1] * 0.4).sin().square()
    m = mesh.Mesh(c, z, q, alpha, (1, 1, 1), 40, 10)
    e, y, res = m.energy(x, damp, 24)
    e0, y0 = exact((x, c, z), damp)
    torch.testing.assert_close(e, e0, atol=1e-6, rtol=0)
    torch.testing.assert_close(y, y0, atol=5e-8, rtol=0)
    assert res < 1e-9
    grad = torch.autograd.grad(e, x, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(e0, x)[0], atol=2e-6, rtol=0)
    for k in (0, 1):
        assert abs(y[z == k, 0].sum()) < 1e-12
    shifted = x.detach() + c[0] - c[2]
    e1, _, _ = m.energy(shifted, damp.detach(), 24, initial=y)
    torch.testing.assert_close(e1, e, atol=1e-9, rtol=0)
    with pytest.raises(ValueError):
        mesh.Mesh(c, z, q, alpha, (1, 1, 1), 30, 10)
    with pytest.raises(ValueError):
        mesh.Mesh(c, z, q + 1, alpha, (1, 1, 1))


def test_pairs_and_tails():
    common = {
        "pair": [0, 1],
        "radial": [1.0, 0.0, 0.0],
        "seed": 1,
        "step": 10,
        "before": 3.0,
        "after": 2.6,
    }
    rows = [dict(common, kind=k) for k in ("ordinary", "targeted")]
    v = np.zeros((2, 289))
    v[1, 1] = -0.95
    v[1, 4] = 0.95
    out = observables.paired(v, rows)
    assert out["ordinary"]["passed"] and not out["targeted"]["passed"]
    assert out["pair_change_rmse"] == 0.95
    with pytest.raises(ValueError):
        observables.paired(v, rows[::-1])
    v[0, 0] = np.nan
    with pytest.raises(ValueError):
        observables.summary(v)


def test_selection_is_strict():
    from copy import deepcopy

    from .fit import REFERENCE, choice

    baseline = {
        "archive": {"passed": True, "force_rmse": 0.05},
        "corners": {"passed": True},
        "ordinary": {"passed": True},
        "targeted": {"passed": False, "max": 1.1},
        "folds": [{"misses": 0}],
        "grid": {k: {"min_compressed": 1.0, "reversals": 0} for k in ("full", "held")},
    }
    new = deepcopy(baseline)
    new["targeted"] = {"passed": True, "max": 0.3}
    results = {REFERENCE: baseline, "updated": new}
    assert choice(results) == (["updated"], "updated")
    for field, name, value in [
        ("archive", "force_rmse", 0.053),
        ("ordinary", "passed", False),
        ("corners", "passed", False),
        ("targeted", "max", 1.15),
    ]:
        trial = deepcopy(results)
        trial["updated"][field][name] = value
        assert choice(trial) == ([], REFERENCE)
    new["grid"]["held"]["reversals"] = 1
    assert choice(results) == ([], REFERENCE)


def test_fused_spline_layout():
    pytest.importorskip("triton")
    from .mesh_cuda import compressed

    c = torch.eye(3, dtype=torch.double) * 14.68
    q = c.new_tensor([2, -1, -1])
    z = torch.tensor([0, 1, 1])
    x = c.new_tensor(
        [[3.3, 15.0, -2.04], [0.011, 4.0, 5.0], [1.0, 1.2, 0.04]]
    ).requires_grad_()
    for order in (4, 8, 10):
        plan = mesh.Mesh(c, z, q, torch.ones_like(q), (1, 1, 1), 40, order)
        indices, weights = compressed(plan, x)
        assert indices.dtype == torch.int32 and weights.is_contiguous()
        assert int(indices.min()) >= 0 and int(indices.max()) < 40
        w = torch.arange(order, dtype=x.dtype).square()
        for i in (0, 1):
            g = torch.autograd.grad((weights[:, i] @ w).sum(), x, retain_graph=True)[0]
            torch.testing.assert_close(g, weights[:, i + 1] @ w, atol=1e-11, rtol=1e-11)
