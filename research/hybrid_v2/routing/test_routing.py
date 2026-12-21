import numpy as np
import pytest
import torch

from compact_mlff.physics import benefit
from compact_mlff.physics.contact_fit import contact_fit

from . import features
from .features import target
from .score import profile


def test_contact_profile():
    rng = np.random.default_rng(411)
    X = rng.normal(size=(30, 7, 8))
    P = np.eye(8)[:2]
    c = np.array([-0.3, 0.5])
    delta = rng.normal(size=(30, 7, 2))
    contact = rng.normal(size=(2, 2))
    y = 0.4 * delta[:, :, 0] + 0.03 * rng.normal(size=(30, 7))
    W, B, rows = profile(X, y, P, c, delta, contact, 0.001)
    for i, r in enumerate(rows):
        a = r["amplitude"]
        w, b = contact_fit(X, y - a * delta[:, :, i], 0.001, P, c + a * contact[:, i])
        np.testing.assert_allclose(w, W[:, i + 1], atol=1e-8)
        assert B[i + 1] == pytest.approx(b, abs=1e-8)
        assert r["min_contact"] >= 0.25 - 1e-7
        assert 0 <= a <= 1


def test_nested_labels(monkeypatch, tmp_path):
    split = np.repeat(np.arange(4), 2)

    def fetch(key):
        held = list(map(int, key[4:]))
        assert 2 in held and len(held) == 2
        test = np.flatnonzero(np.isin(split, held))
        d = np.zeros((len(test), 289, 2))
        d[:, :, 0] = 2.0
        d[:, :, 1] = 1.0
        path = tmp_path / "fake.npz"
        np.savez(path, indices=test, errors=d)
        return np.load(path)

    monkeypatch.setattr(features, "fetch", fetch)
    y = target(split, 2)
    assert np.isnan(y[split == 2]).all()
    np.testing.assert_allclose(y[split != 2], 9.0)


def test_budget_and_boundaries():
    s = torch.linspace(-1, 1, 100, dtype=torch.double, requires_grad=True)
    for b in (0.1, 0.2, 0.3):
        threshold = benefit.calibrate(s.detach().numpy(), b)
        w = benefit.Switch(s, threshold, 0.2).weights(s)
        assert (w > 0).sum() == round(100 * b)
    x = torch.tensor([-0.1, 0.1], dtype=torch.double, requires_grad=True)
    y = benefit.Switch(x, -0.1, 0.2).weights(x)
    grad = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    assert grad.abs().max() < 1e-10
    assert torch.autograd.grad(grad.sum(), x)[0].abs().max() < 1e-10
    with pytest.raises(ValueError):
        benefit.calibrate([1], 1.0)


def test_species_specific_predictor():
    rng = np.random.default_rng(43)
    x = rng.normal(size=(80, 2, 3))
    z = np.tile([0, 1], (80, 1))
    y = x[:, :, 0] * (1 - 2 * z) * 0.01
    reg = benefit.train_benefit(x, z, y)
    pred = benefit.predict_gain(torch.tensor(x), torch.tensor(z), reg).numpy()
    assert np.corrcoef(pred.flatten(), y.flatten())[0, 1] > 0.99


def test_species_calibration_excludes_test_melt():
    from .balanced import adjust

    rng = np.random.default_rng(52)
    z = np.tile([0, 1, 1], (20, 1))
    x = rng.normal(size=(20, 3, 2))
    used = np.arange(20) < 15
    reg = {"coef": [[0.01, 0.01], [0.01, 0.01]], "bias": [0.5, -0.5]}
    res, levels = adjust(reg, x, z, used)
    x[~used] += 1000
    assert adjust(reg, x, z, used)[1] == levels
    scores = benefit.predict_gain(torch.tensor(x), torch.tensor(z), res).numpy()
    for k in (0, 1):
        assert (scores[used][z[used] == k] > 0).mean() == pytest.approx(0.2)
