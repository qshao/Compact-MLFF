import numpy as np
import pytest
from ion_fit import regress
from ion_model import graph

from .curve_data import SPEC, matrix
from .curve_eval import energy, predict
from .curve_fit import fit, folds, targets
from .pilot import frames
from .salts_v2 import batch


def test_fold_integrity():
    groups = np.repeat([3, 7, 9, 10, 15], [8, 4, 4, 4, 2])
    assignment = folds(groups)
    assert len(np.unique(assignment)) == 4
    for seed in set(groups):
        assert len(set(assignment[groups == seed])) == 1
    with pytest.raises(ValueError):
        folds([0, 1, 1])


def test_multi_target_ridge():
    rng = np.random.default_rng(774)
    D = rng.normal(size=(12, 10, 704))
    y = rng.normal(size=D.shape[:2])
    y[:, 0] -= 150
    fits, _ = fit(D, y, np.repeat(np.arange(4), 3))
    original = np.concatenate(
        (D[:, :, :42], D[:, :, 702:], np.zeros((12, 10, 2))), axis=-1
    )
    for mode in ("local", "formal"):
        p = fits["radial_" + mode]
        w, b = regress(original, y, mode, 42, 3)[p["ridge"], 0.0]
        np.testing.assert_allclose(w, p["weights"], atol=1e-9)
        assert abs(p["offset"] - b) < 1e-9


@pytest.mark.parametrize("name", ["nacl", "mgcl2"])
def test_energy_gradient(name):
    a = (frames("train") if name == "nacl" else batch(4, "train"))[0]
    D = matrix(name, a)
    g = graph(a, SPEC[name])
    base = targets(D[None], np.zeros((1, len(D))))
    for mode, target in base.items():
        w = np.random.default_rng(33).normal(scale=0.01, size=702)
        p = {"weights": w.tolist(), "offset": -0.13}
        key = "expanded_" + mode
        e, f = predict(name, key, p, g)
        ref = D[:, :702] @ w - target[0]
        ref[0] += len(a) * p["offset"]
        np.testing.assert_allclose(np.r_[e, f.ravel()], ref, rtol=0, atol=1e-8)
        h = 1e-5
        x = g[0].clone()
        x[0, 0] += h
        pos = energy(name, key, p, (x, *g[1:])).item()
        x[0, 0] -= 2 * h
        neg = energy(name, key, p, (x, *g[1:])).item()
        assert abs((pos - neg) / (2 * h) + f[0, 0]) < 1e-4
