import numpy as np
import pytest
from ase.neighborlist import neighbor_list

from liquid import block
from mixtures import edges
from salts import MATERIALS, inorganic
from stages_qe import convergence


def test_second_images():
    a, _, _ = inorganic(MATERIALS[-1], 8303)
    a.rattle(0.08)
    a.wrap()
    L = a.cell[0, 0]
    assert L < 12
    ij, s = edges(a.positions, L, 6.0, 1.0)
    i, j, shift = neighbor_list("ijS", a, 6.0)
    assert sorted(map(tuple, np.c_[i, j, shift])) == sorted(map(tuple, np.c_[ij.T, s]))
    with pytest.raises(ValueError):
        edges(a.positions, 8.0, 6.0, 1.0)
    with pytest.raises(ValueError):
        edges(a.positions, L, 6.0, 4.0)


def test_static_crystal_rejected():
    a, _, _ = inorganic(MATERIALS[-1], 8303)
    b = block(a, [{"T": 1100, "x": a.positions}] * 10)
    assert b["order"] > 0.99 and b["exchange"] == 0 and b["msd_A2"]["Li"] == 0


@pytest.mark.parametrize("name", ["licl-050", "bmim-tfsi"])
def test_no_blind_references(name):
    with pytest.raises(ValueError, match="Reserved"):
        convergence(name, 0)


def test_composition_origins():
    from mixture_fit import at, regression

    rng = np.random.default_rng(123)
    X = rng.normal(size=(8, 193, 7))
    X[:, :, 3:] = 0
    x = np.repeat([0.0, 0.25, 0.75, 1.0], 2)
    w = np.array([1.0, -0.25, 0.02])
    y = X[:, :, :3] @ w
    y[:, 0] += 64 * (x * 27.0 - 730.0)
    fit = regression(X, y, x, 3, ridge=1.0e-12)
    np.testing.assert_allclose(fit["weights"], w, atol=1e-10)
    assert at(fit, 0.5)["offset"] == pytest.approx(-716.5)
    pure = regression(X[:2], y[:2], x[:2], 3)
    with pytest.raises(ValueError):
        at(pure, 0.5)


def test_perturbation():
    from transfer_data import paired

    a, _, _ = inorganic(MATERIALS[0], 8304)
    b, m = paired(a, 423)
    mask = a.get_all_distances(mic=True)[m["site"]] <= 4.0
    np.testing.assert_array_equal(a.positions[mask], b.positions[mask])
    assert 0 < np.linalg.norm(a.positions - b.positions, axis=1).max() <= 0.1500001
