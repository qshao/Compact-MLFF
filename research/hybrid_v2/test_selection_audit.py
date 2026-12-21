import numpy as np
import pytest
from ion_fit import regress

from . import selection_audit as audit


def test_penalty_matches_direct_solve():
    rng = np.random.default_rng(644)
    X = rng.normal(size=(30, 10, 18))
    y = rng.normal(size=(30, 10))
    y[:, 0] -= 82000
    idx = np.arange(3, 30)
    eq = audit.equations(X, y, idx, *audit.gram(X, y, idx))
    w, b = audit.solution(eq, 18, 0.0001)
    ref = regress(np.pad(X[idx], ((0, 0), (0, 0), (0, 4))), y[idx], "local", 18, 3)[
        0.0001, 0.0
    ]
    np.testing.assert_allclose(w, ref[0], atol=1e-9)
    assert abs(b - ref[1] * 3) < 1e-9


def test_held_melt_invisible(monkeypatch):
    monkeypatch.setattr(audit, "BASES", (6, 12))
    rng = np.random.default_rng(26)
    X = rng.normal(size=(40, 10, 12))
    y = rng.normal(size=(40, 10))
    g = np.repeat(np.arange(5), 8)
    idx = np.flatnonzero(g != 3)
    before = audit.tune(X, y, g, idx)
    y[g == 3] *= 1e5
    X[g == 3] *= 1e5
    after = audit.tune(X, y, g, idx)
    for k in before:
        for a, b in zip(before[k], after[k], strict=True):
            np.testing.assert_array_equal(a, b)


def test_intact_pairs():
    groups = np.repeat(np.arange(8), 32)
    subsets = dict(audit.draws("mgcl2", groups, 4))
    assert len(subsets) == 10
    for seed in audit.DRAWS:
        idx = subsets[f"128-{seed}"]
        assert not np.any(groups[idx] == 4)
        assert np.all(idx[::2] + 1 == idx[1::2])
        np.testing.assert_array_equal(subsets[f"32-{seed}"], idx[:32])
    groups[0] = 4
    with pytest.raises(ValueError):
        list(audit.draws("mgcl2", groups, 4))
