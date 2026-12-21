import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.distance import cdist

from .refine import evaluate, field, select
from .robust_checks import predict
from .robustness import fit


def test_field_periodic_and_equivariant():
    a = Atoms("NaCl", positions=[[1, 2, 3], [9, 2, 3]], cell=[10] * 3, pbc=True)
    np.testing.assert_allclose(field(a), [[-0.25, 0, 0], [-0.25, 0, 0]])
    a.positions[1, 0] -= 10
    a.rotate(90, "z", center=(0, 0, 0))
    np.testing.assert_allclose(field(a), [[0, -0.25, 0], [0, -0.25, 0]], atol=1e-13)


@pytest.mark.parametrize("unit", [1, 2])
def test_selection_blind(unit):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(50, unit, 10, 8))
    y = rng.normal(size=X.shape[:-1])
    groups = np.arange(50) % 10
    sites = np.zeros(50, dtype=int)
    dist = cdist(X[:, 0, 0], X[:, 0, 0])
    cost = rng.uniform(20, 40, 50)
    J = X.reshape(50, -1, 8)
    info = J.transpose(0, 2, 1) @ J
    pool = np.flatnonzero(groups < 8)
    test = np.flatnonzero(groups >= 8)
    idx = pool[:16]
    unknown = np.setdiff1d(np.arange(50), idx)
    for method in ("original_order", "physics", "cost"):

        def pick(method=method):
            return select(
                method,
                X,
                y,
                idx,
                pool,
                groups,
                sites,
                dist,
                cost,
                np.arange(50),
                info,
                4,
            )

        choice = pick()
        y[unknown] += 1e3
        cost[unknown] *= 10
        np.testing.assert_array_equal(choice, pick())
        assert len(set(choice)) == 20 and not set(choice).intersection(test)
        assert evaluate(X, y, choice, test, sites, cost)["labels"] == 20 * unit


def test_tail_and_offset():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 10, 8))
    w = rng.normal(size=8)
    y = X @ w
    y[:, 0] += 50
    for tail in (True, False):
        coeff, b = fit(X, y, np.arange(30), tail)
        np.testing.assert_allclose(w, coeff, atol=0.001)
        assert b == pytest.approx(50, abs=0.001)


def test_core_scaled_energy_force():
    a = Atoms("NaCl", positions=[[0, 0, 0], [2.2, 0, 0]], cell=[12] * 3, pbc=True)
    model = {"core_scale": 0.25, "weights": [0.0] * 702, "offset": 0.0}
    e, f = predict("nacl", model, a)
    assert e == pytest.approx(0.25)
    assert f[1, 0] == pytest.approx(7 * e)
    with pytest.raises(ValueError):
        predict("nacl", dict(model, core_scale=0), a)


@pytest.mark.parametrize("name", ["nacl", "mgcl2"])
def test_reference_on_previous_development(name):
    from .pilot import frames
    from .research_candidate import reference
    from .salts_v2 import batch

    a = frames("validation")[0] if name == "nacl" else batch(4, "validation")[0]
    energy, force = reference(name, a)
    assert abs(energy - a.get_potential_energy()) / len(a) < 0.005
    assert np.linalg.norm(force - a.get_forces(), axis=1).max() < 0.35
    with pytest.raises(ValueError):
        reference("nacl" if name == "mgcl2" else "mgcl2", a)
