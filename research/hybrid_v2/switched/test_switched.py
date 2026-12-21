import numpy as np
import pytest
import torch
from ion_model import graph

from compact_mlff.physics import ionic_experts, switched

from ..experts.test_experts import sample
from .cache import MG
from .ordered import ordered_rows


def test_guard_force_and_curvature():
    r = torch.tensor([1.55, 1.8, 2.1, 2.3], dtype=torch.float64, requires_grad=True)
    force = -torch.autograd.grad(switched.guard(r).sum(), r, create_graph=True)[0]
    stiffness = -torch.autograd.grad(force.sum(), r)[0]
    assert force[0] > force[1] > force[2] == force[3] == 0
    assert stiffness[0] > stiffness[1] > stiffness[2] == stiffness[3] == 0


def test_unchanged_modules():
    g = graph(sample(), MG)
    damp, _, rep, angles = ionic_experts.environments(g)
    _, d, f, *_ = switched.local(g, "guarded")
    torch.testing.assert_close(d, damp)
    torch.testing.assert_close(f, rep)
    torch.testing.assert_close(switched.local(g, "dense")[2][9:], angles)


@pytest.mark.parametrize("mode", ["short", "adaptive", "guarded", "dense"])
def test_gradients(mode):
    a = sample()

    def energy():
        g = graph(a, MG)
        x = g[0].requires_grad_()
        core, _, f, *_ = switched.local(g, mode)
        return core + f.sum() * 0.001, x

    e, x = energy()
    d = torch.autograd.grad(e, x)[0]
    assert d.sum(0).norm() < 1e-9
    h = 1e-5
    a.positions[4, 2] += h
    plus = energy()[0].item()
    a.positions[4, 2] -= 2 * h
    assert (plus - energy()[0].item()) / (2 * h) == pytest.approx(
        d[4, 2].item(), abs=1e-6
    )


def test_sparse_index_and_empty_support():
    x = torch.zeros((6, 3), dtype=torch.double)
    z = torch.tensor([0, 0, 1, 1, 1, 1])
    i = torch.arange(6).repeat_interleave(6)
    j = torch.arange(6).repeat(6)
    # Artificial directed graph with each Mg seeing four Cl, each Cl two Mg.
    keep = z[i] != z[j]
    i, j = i[keep], j[keep]
    s = torch.zeros((len(i), 3), dtype=x.dtype)
    s[:, 0] = 2.5

    def evaluate():
        return switched.local((x, torch.eye(3, dtype=x.dtype), z, i, j, s), "adaptive")

    _, _, features, short, gate = evaluate()
    assert not short.any() and not gate.any() and not features.any()
    s[((i == 1) & (j == 5)) | ((i == 5) & (j == 1)), 0] = 2.12
    _, _, features, short, gate = evaluate()
    assert short.tolist() == [False, True, False, False, False, True]
    assert torch.equal(short, gate > 0) and features[9:].abs().sum() > 0


def test_ordered_constraints():
    p = np.arange(12.0).reshape(6, 2)
    c = np.arange(6.0) ** 2
    w = np.array([1.0, -0.3])
    rows, b = ordered_rows(p, c)
    v = (p @ w + c).reshape(-1, 3)
    np.testing.assert_allclose(
        (rows @ w + b).reshape(-1, 3), np.c_[-np.diff(v, axis=1), v[:, 2]]
    )
    with pytest.raises(ValueError):
        ordered_rows(p[:4], c[:4])


def test_scan_sensitivity():
    from .report import diagnostics

    rows = [{"r": 1.45 + 0.05 * k, "force": float(20 - k)} for k in range(14)]
    for step in (2, 5, 7, 10):
        rows[step]["environment"] = [[0.0, 0.0], [0.1, -0.2]]
    record = {"rows": rows, "parent": "example"}
    assert diagnostics([record])["nonmonotone_parents"] == 0
    rows[1]["force"] = 21.0
    observed = diagnostics([record])
    assert observed["nonmonotone_parents"] == 1
    assert observed["max_neighbor_force_change"] == 0.2
    with pytest.raises(ValueError):
        diagnostics([record, record])
