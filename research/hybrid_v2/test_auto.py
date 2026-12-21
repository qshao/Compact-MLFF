"""Regression and split-isolation checks for the physics search."""

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.distance import cdist

from compact_mlff.physics.projection import (
    constrained_amplitudes,
    grouped_path,
    ridge_map,
)

from .auto_acquire import acquire
from .auto_physics import core_matrix, predict
from .auto_search import target
from .robustness import fit


def test_projection_matches_scalar_fits():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(24, 13, 6))
    T = rng.normal(size=(24, 13, 4))
    T[:, 0, 0] += 100
    a = np.array([1.0, 0.2, 0.6, 0.75])
    groups = np.arange(len(X)) % 3
    residual, W, b = grouped_path(X, T, groups, 1e-4)
    for g in range(3):
        idx = np.flatnonzero(groups != g)
        w, c = fit(X, T @ a, idx)
        test = groups == g
        d = X[test] @ w - (T @ a)[test]
        d[:, 0] += c
        np.testing.assert_allclose(residual[test] @ a, d, atol=1e-10)
    w, c = fit(X, T @ a, np.arange(len(X)))
    np.testing.assert_allclose(W @ a, w)
    assert b @ a == pytest.approx(c)
    with pytest.raises(ValueError):
        ridge_map(X, T, 0)
    with pytest.raises(ValueError):
        grouped_path(X, T, np.zeros(len(X)), 1e-4)


def test_constraint_and_infeasible():
    r = np.zeros((10, 4, 2))
    r[:, 1, :] = [-0.1, 1.0]
    assert constrained_amplitudes(r, np.array([[0.0, 1.0]]))[0] == pytest.approx(0.25)
    assert constrained_amplitudes(r, np.array([[-3.0, 1.0]])) is None
    with pytest.raises(ValueError):
        constrained_amplitudes(r, np.array([[0.0, np.nan]]))


def test_channel_order():
    a = Atoms("NaCl", positions=[[0, 0, 0], [2.2, 0, 0]], cell=[12] * 3, pbc=True)
    model = {
        "system": "nacl",
        "mode": "local",
        "decay": 6.0,
        "weights": [0.0] * 372,
        "offset": 0.0,
        "amplitudes": [0.1, 0.4, 0.8],
    }
    e, f = predict("nacl", model, a)
    assert e == pytest.approx(0.4)
    assert f[1, 0] == pytest.approx(2.4)
    T = np.zeros((1, 7, 11))
    T[0, :, 2:] = -core_matrix("nacl", a)
    np.testing.assert_allclose(-target("nacl", T, model)[0], np.r_[e, f.ravel()])


@pytest.mark.parametrize("unit", [1, 2])
def test_acquisition_cannot_see_hidden_labels(unit):
    rng = np.random.default_rng(75)
    X = rng.normal(size=(60, unit, 7, 8))
    y = rng.normal(size=X.shape[:-1])
    groups = np.arange(60) % 10
    idx = np.arange(16)
    pool = np.arange(40)
    dist = cdist(X[:, 0, 0], X[:, 0, 0])
    cost = rng.uniform(1, 2, 60)

    def select(method):
        return acquire(
            method,
            X,
            y,
            idx,
            pool,
            groups,
            0.001,
            np.zeros(60, dtype=int) if unit == 2 else None,
            dist,
            np.arange(60),
            cost,
        )

    for method in ("original_order", "uncertainty", "response_diversity", "cost"):
        first = select(method)
        assert len(set(first)) == len(idx) + 8 // unit
        assert np.isin(first, pool).all()
        y[16:] += 1e5
        cost[16:] *= 3
        np.testing.assert_array_equal(first, select(method))


def test_guarded_update():
    from compact_mlff.physics.contact_fit import contact_fit

    rng = np.random.default_rng(27)
    X = rng.normal(size=(30, 10, 3))
    y = X @ np.array([-0.2, 0.1, 0.7])
    y[:, 0] += 77
    rows = np.array([[1.0, 0, 0], [0.0, 1.0, 0]])
    w, b = contact_fit(X, y, 0.0001, rows, np.zeros(2))
    np.testing.assert_allclose(w[:2], [0.25, 0.25], atol=1e-7)
    assert abs((y[:, 0] - X[:, 0] @ w - b).mean()) < 1e-8
    w, b = contact_fit(X, y, 0.0001, rows, np.ones(2))
    W, B = ridge_map(X, y[:, :, None], 0.0001)
    np.testing.assert_allclose(w, W[:, 0])
    assert b == pytest.approx(B[0])


def test_shared_feasibility():
    from .auto_control import shared

    r = np.ones((5, 4, 2))
    assert shared(r, np.array([[0.0, 1.0]])) == pytest.approx(0.25)
    assert shared(r, np.array([[0.0, 1.0], [0.0, -1.0]])) is None


@pytest.mark.parametrize("name", ["nacl", "mgcl2"])
def test_research_export(name, tmp_path):
    from ase.io import read as load_xyz

    from compact_mlff.study.storage import read, sha256

    from .auto_export import PACKAGE, reference

    manifest = read(PACKAGE / "static-files.json")
    for key, digest in manifest.items():
        assert sha256(PACKAGE / key) == digest
    rows = load_xyz(PACKAGE / f"{name}-candidates.extxyz", ":")
    assert len(rows) == 8 and all(a.calc is None for a in rows)
    a = rows[0]
    e, f = reference(name, a)
    assert np.isfinite(e) and f.shape == a.positions.shape
    np.testing.assert_allclose(f.sum(0), 0.0, atol=1e-3)
    if name == "mgcl2":
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            site = a.info["site"]
            inside = a.get_distances(site, range(len(a)), mic=True) <= 4
            np.testing.assert_array_equal(a.positions[inside], b.positions[inside])
            assert np.linalg.norm(a.positions[~inside] - b.positions[~inside]) > 0
    (tmp_path / "static-files.json").write_bytes(
        (PACKAGE / "static-files.json").read_bytes()
    )
    (tmp_path / f"{name}-fit.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed file"):
        reference(name, a, tmp_path)


def test_outer_split_receipts():
    from compact_mlff.study.storage import read

    from .auto_export import PACKAGE

    static = read(PACKAGE / "static.json")
    for name, n in (("nacl", 18), ("mgcl2", 13)):
        results = static[name]
        held = [g for trial in results["selection"].values() for g in trial["held"]]
        assert len(held) == len(set(held)) == n
        for budget in results["acquisition"].values():
            assert all(method["min_after"] >= 0.25 - 1e-5 for method in budget.values())
