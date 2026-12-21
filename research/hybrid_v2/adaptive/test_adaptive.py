import numpy as np
import pytest
import torch
from polarization import Induction

from compact_mlff.physics.adaptive_response import AdaptiveResponse, Policy, charge_map
from compact_mlff.physics.ionic_response import COULOMB, Response

from .oracle import oracle

X = torch.tensor(
    [[2, 2, 2], [6, 6, 6], [4, 2, 2], [6, 4, 6], [3, 7, 8], [8, 6, 5]],
    dtype=torch.double,
)
Z = torch.tensor([0, 0, 1, 1, 1, 1])
CELL = torch.eye(3, dtype=torch.double) * 10


def args(x, z=Z):
    solver = Induction(CELL, limit=5)
    return (
        x,
        x.new_tensor([2.0, -1.0])[z],
        z,
        x.new_tensor([0.08, 2.0])[z],
        solver.k,
        solver.weights,
        solver.self_field,
    )


def test_limits():
    x = X.clone().requires_grad_()
    model = AdaptiveResponse(*args(x))
    policy = Policy(0.005, 0.2)
    light = model.solve(policy, uniform=0)
    assert light[0] is model.base and not light[1].any()
    dense = model.solve(policy, uniform=1)
    ref = Response(*args(x)).solve(hardness=8.0)
    for i in range(3):
        torch.testing.assert_close(dense[i], ref[i], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        torch.autograd.grad(dense[0], x)[0],
        torch.autograd.grad(ref[0], x)[0],
        atol=1e-9,
        rtol=1e-9,
    )


def test_switching_force():
    x = X.clone().requires_grad_()
    model = AdaptiveResponse(*args(x))
    s = 0.5 * COULOMB * (model.qscore / 8 + model.pscore)
    policy = Policy(float(s.detach().median()), float(s.detach().max() * 1.3))
    e, q, mu, g, res = model.solve(policy)
    assert 0 < (g > 0).sum() < len(g) and res < 1e-10
    assert e <= model.base and abs(q.sum()) < 1e-10
    assert torch.all(q[g == 0] == 0)
    grad = torch.autograd.grad(e, x)[0]
    assert grad.sum(0).norm() < 1e-10
    direction = torch.arange(18, dtype=x.dtype).cos().reshape_as(x)

    def energy(a):
        return AdaptiveResponse(*args(a)).solve(policy)[0]

    h = 1e-5
    num = (energy(X + h * direction) - energy(X - h * direction)) / (2 * h)
    torch.testing.assert_close(num, (grad * direction).sum(), rtol=1e-6, atol=1e-7)
    p = torch.tensor([4, 3, 0, 2, 1, 5])
    moved = X[p] + X.new_tensor([0.23, 0.34, 0.19])
    moved[0] += CELL[0]
    e2, q2, mu2, g2, _ = AdaptiveResponse(*args(moved, Z[p])).solve(policy)
    for left, right in [(e, e2), (q[p], q2), (mu[p], mu2), (g[p], g2)]:
        torch.testing.assert_close(left, right)


def test_no_active_atoms_and_singleton(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Empty gate invoked solve")

    monkeypatch.setattr(torch.linalg, "cholesky", forbidden)
    model = AdaptiveResponse(*args(X))
    assert model.solve(Policy(1e5, 1e6))[0] is model.base
    g = torch.tensor([0.5, 0.3, 0.7], dtype=torch.double)
    mat = charge_map(torch.tensor([0, 1, 1]), g)
    assert mat[0].norm() == 0
    assert mat.sum(dim=0).norm() < 1e-12


def test_c2_boundaries():
    with pytest.raises(ValueError):
        Policy(1.0, 1.0)
    x = torch.tensor([0.0, 0.1, 0.3, 0.4], dtype=torch.double, requires_grad=True)
    w = Policy(0.1, 0.3).weights(x)
    torch.testing.assert_close(w, x.new_tensor([0, 0, 1, 1]))
    first = torch.autograd.grad(w.sum(), x, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), x)[0]
    assert first.norm() < 1e-10 and second.norm() < 1e-10


def test_budget_per_frame():
    v = np.array([[2.0, 1.0, 1.0, 3.0], [1.0, 1.0, 1.0, 1.0]])
    heavy = np.array([[0.0, 0.0, 1.0, 2.0], [2.0, 2.0, 2.0, 2.0]])
    r = oracle(v, heavy, 0.25)
    assert r["fraction"] == 0.125 and r["maximum"] == 2


def test_policy_can_reject_all():
    from .report import shortlist

    models = {
        m: {
            "all": {"response": 0.02},
            "gates": dict.fromkeys(("energy_meV_atom", "rmse", "p95", "max"), "pass"),
        }
        for m in ("light", "sparse", "medium", "three", "coupled8")
    }
    cost = {"light": 1, "sparse": 2, "medium": 3, "coupled8": 4}
    models["light"]["all"]["response"] = 0.023
    assert shortlist(models, cost) == "sparse"
    models["sparse"]["gates"]["max"] = "fail"
    del models["medium"]["gates"]["p95"]
    assert shortlist(models, cost) is None
