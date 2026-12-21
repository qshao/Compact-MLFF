import numpy as np
import pytest

from compact_mlff.physics.projection import ridge_map

from .information import combine, info, query, stats, vector


def test_joint_energy_centering_and_information():
    rng = np.random.default_rng(773)
    x = rng.normal(size=(15, 13, 20))
    y = rng.normal(size=(15, 13, 2))
    x[10:, 0] += 3
    y[10:, 0] += 7
    base = stats(x[:10], y[:10])
    update = stats(x[10:], y[10:])
    h0, reg, _, _ = combine(base, None, 0.001, 12)
    h, _, w, b = combine(base, update, 0.001, 12)
    want, offset = ridge_map(x, y, 0.001)
    np.testing.assert_allclose(w, want, atol=1e-11)
    np.testing.assert_allclose(b, offset, atol=1e-11)
    q = x[0, 1:]
    initial, v0 = info(h0, reg, q)
    after, v1 = info(h, reg, q)
    assert after > initial and 0 < v1 < v0
    assert after == pytest.approx(0.5 * np.linalg.slogdet(h + np.diag(reg))[1])


@pytest.mark.parametrize("salt", ["nacl", "mgcl2"])
def test_response_design_matches_force_difference(salt):
    rng = np.random.default_rng(22)
    x = rng.normal(size=(6, 13, 8))
    sites = np.array([2, 3, 0])
    w = rng.normal(size=8)
    np.testing.assert_allclose(
        query(salt, x, sites) @ w, vector(salt, x @ w, sites).ravel(), atol=1e-12
    )
    if salt == "mgcl2":
        with pytest.raises(ValueError, match="Missing"):
            query(salt, x, -np.ones_like(sites))


def test_fixed_penalty_and_vector_units():
    from .response import rms

    assert rms(np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]])) == pytest.approx(5.0)
    rng = np.random.default_rng(816)
    x = rng.normal(size=(8, 7, 4))
    y = rng.normal(size=(8, 7, 1))
    stats0 = stats(x[:4], y[:4])
    _, reg, _, _ = combine(stats0, None, 0.01, 6)
    h, _, w, _ = combine(stats0, stats(x[4:], y[4:]), 0.01, 6, reg)
    f = x[:, 1:].reshape(-1, 4)
    ec = x[:, 0] - x[:, 0].mean(0)
    rhs = f.T @ y[:, 1:].reshape(-1, 1) + 24 * ec.T @ y[:, 0]
    np.testing.assert_allclose((h + np.diag(reg)) @ w, rhs, atol=1e-10)
