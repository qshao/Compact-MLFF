import numpy as np
import pytest
import torch

from compact_mlff.physics import neighborhood as nb

from . import fit
from .fit import calibrate, gain, light_error


def test_counterfactual_gain_counts_all_neighbors():
    err = np.array([[[1.0, 0, 0], [0, 2, 0], [0.0, 0, 0]]])
    delta = np.array([[[[-1.0, 0, 0], [0, -1, 0], [1.0, 0, 0]]]])
    domain = np.array([[[1.0, 1.0, 0.5]]])
    shell = np.array([[[1.0, 0.2, 0.0]]])
    assert gain(err, delta, domain, shell).item() == pytest.approx((1 + 3 - 0.5) / 2)
    assert gain(err, -delta, domain, shell).item() < 0
    with pytest.raises(ValueError):
        gain(err, delta, domain, shell * 0)


def test_overlap_and_boundary_derivatives():
    scores = torch.tensor([0.5, 0.5], dtype=torch.double)
    r = torch.tensor([2.6, 3.1, 3.6], dtype=torch.double, requires_grad=True)
    shell = nb.taper(r, 2.6, 3.6).repeat(2, 1)
    gate = nb.shared_gate(shell, scores, {"threshold": 0.0, "width": 1.0})
    torch.testing.assert_close(gate, r.new_tensor([0.75, 1 - 0.75**2, 0]))
    grad = torch.autograd.grad(gate.sum(), r, create_graph=True)[0]
    second = torch.autograd.grad(grad.sum(), r)[0]
    assert grad[1] < 0
    for value in (grad, second):
        assert value[[0, 2]].norm() < 1e-10


def test_unique_active_budget():
    shell = np.array([[[1.0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]]])
    scores = np.array([[3.0, 2.0, 1.0]])
    # Shared atom 1 contributes once. The two top-covered ions have equal scores.
    assert calibrate(scores, shell, 75) == 2.0
    with pytest.raises(ValueError):
        calibrate(scores, shell * 0, 20)


def test_nested_force_exclusion(monkeypatch, tmp_path):
    split = np.repeat(np.arange(4), 2)

    def archive(key):
        held = list(map(int, key[4:]))
        assert 1 in held and len(held) == 2
        idx = np.flatnonzero(np.isin(split, held))
        p = tmp_path / "fold.npz"
        np.savez(p, indices=idx, errors=np.ones((len(idx), 289, 2)))
        return np.load(p)

    monkeypatch.setattr(fit, "original", archive)
    d = light_error(split, 1)
    assert np.isnan(d[split == 1]).all()
    assert (d[split != 1] == 1).all()
