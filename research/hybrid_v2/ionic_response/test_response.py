import pytest
import torch
from polarization import Induction

from compact_mlff.physics.ionic_response import Response

CELL = torch.eye(3, dtype=torch.double) * 10
X = torch.tensor(
    [[2, 2, 2], [6, 6, 6], [4, 2, 2], [6, 4, 6], [3, 7, 8], [8, 6, 5]],
    dtype=torch.double,
)
Z = torch.tensor([0, 0, 1, 1, 1, 1])


def build(x, z=Z):
    solver = Induction(CELL, limit=4)
    q = x.new_tensor([2.0, -1.0])[z]
    alpha = x.new_tensor([0.08, 2.0])[z]
    return Response(x, q, z, alpha, solver.k, solver.weights, solver.self_field)


@pytest.mark.parametrize(
    ("h", "dipole"), [(None, True), (2.0, False), (2.0, True), (8.0, True)]
)
def test_stationarity_and_invariance(h, dipole):
    x = X.clone().requires_grad_()

    def run(coords, z=Z):
        return build(coords, z).solve(hardness=h, dipoles=dipole)

    e, q, mu, r = run(x)
    assert r < 1e-10 and e.item() < 0
    for i in (0, 1):
        assert abs(q[Z == i].sum()) < 1e-12
    force = -torch.autograd.grad(e, x)[0]
    assert force.sum(0).norm() < 1e-10
    direction = torch.arange(18, dtype=x.dtype).cos().reshape_as(x)
    step = 1e-5
    num = (run(X + step * direction)[0] - run(X - step * direction)[0]) / (2 * step)
    torch.testing.assert_close(num, -(force * direction).sum(), atol=1e-8, rtol=1e-7)
    p = torch.tensor([4, 3, 0, 2, 1, 5])
    moved = X[p] + X.new_tensor([0.23, 0.34, 0.19])
    moved[0] += CELL[0]
    e2, q2, mu2, _ = run(moved, Z[p])
    torch.testing.assert_close(e, e2)
    torch.testing.assert_close(q[p], q2)
    torch.testing.assert_close(mu[p], mu2)


def test_independent_dipole_reference():
    x = X.clone().requires_grad_()
    solver = Induction(CELL, limit=4)
    ref, mu, r, _ = solver(
        x, x.new_tensor([2.0, -1.0])[Z], x.new_tensor([0.08, 2.0])[Z], 48, 1e-12
    )
    assert r < 1e-10
    energy, _, moment, _ = build(x).solve()
    torch.testing.assert_close(energy, ref)
    torch.testing.assert_close(moment, mu)
    torch.testing.assert_close(
        torch.autograd.grad(energy, x)[0],
        torch.autograd.grad(ref, x)[0],
        atol=1e-9,
        rtol=1e-8,
    )


def test_joint_variational_bounds():
    model = build(X)
    coupled = model.solve(hardness=2.0)[0]
    assert coupled <= model.solve(hardness=2.0, dipoles=False)[0]
    assert coupled <= model.solve(hardness=8.0)[0] <= model.solve()[0]
    with pytest.raises(ValueError):
        model.solve(hardness=-0.1)
    with pytest.raises(ValueError):
        model.solve(dipoles=False)
    with pytest.raises(ValueError):
        build(X, torch.zeros_like(Z))
