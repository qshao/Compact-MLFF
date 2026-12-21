import numpy as np
import pytest
from ase import Atoms

from solvent import Topology
from solvent_screen import persist


def test_connectivity():
    a = Atoms(
        "OHCl",
        positions=[[0, 0, 0], [0.98, 0, 0], [3.8, 0, 0]],
        cell=[12] * 3,
        pbc=True,
    )
    a.new_array("fragment", np.array([0, 0, 1]))
    t = Topology(a, {"bonds": [[0, 1]], "formal_fragment_charges": [1, -1]})
    x = a.positions.copy()
    x[1, 0] += 12.0
    t.check(x)
    np.testing.assert_allclose(t.center(a.positions), t.center(x))
    x[1, 0] -= 10
    with pytest.raises(ValueError):
        t.check(x)


def test_hb_survival():
    assert persist([{1}, {1}, set(), {1}, {1}]) == {"25": 2 / 3, "100": 1.0}


def test_molecular_derivatives():
    from molecule_model import Molecular

    a = Atoms(
        "OHCl",
        positions=[[1, 1, 1], [1.97, 1.1, 1], [4, 1, 1]],
        cell=[12] * 3,
        pbc=True,
    )
    a.new_array("fragment", np.array([0, 0, 1]))
    m = Molecular(
        a, {"atoms": 3, "bonds": [[0, 1]], "formal_fragment_charges": [1, -1]}
    )
    m.w[:] = m.w.new_tensor(np.random.default_rng(42).normal(size=len(m.w)) * 0.1)
    e, f = m.predict(a)
    X = m.design(a)
    np.testing.assert_allclose(
        X @ np.r_[m.w.numpy(), 1], np.r_[e, f.ravel()], atol=1e-9
    )
    b = a.copy()
    b.positions[1, 0] += 1e-5
    ep = m.predict(b)[0]
    b.positions[1, 0] -= 2e-5
    em = m.predict(b)[0]
    assert f[1, 0] == pytest.approx((em - ep) / 2e-5, abs=1e-6)
    a.positions[1] += a.cell[1]
    assert m.predict(a)[0] == pytest.approx(e, abs=1e-8)


def test_rigid_long_chain():
    from scipy.spatial.distance import pdist

    from prepack import Rigid

    a = Atoms(
        "C7Cl",
        positions=[[1 + i * 1.3, 1, 1] for i in range(7)] + [[8.0, 2.5, 1]],
        cell=[12] * 3,
        pbc=True,
    )
    a.new_array("fragment", np.array([0] * 7 + [1]))
    fit = Rigid(a)
    x = np.random.default_rng(28).normal(size=fit.initial.shape) * 0.05
    y = fit.pose(x)[0]
    np.testing.assert_allclose(pdist(y[:-1]), pdist(a.positions[:-1]))
    u = np.random.default_rng(29).normal(size=x.shape)
    fd = (fit.objective(x + 1.0e-6 * u)[0] - fit.objective(x - 1.0e-6 * u)[0]) / 2.0e-6
    assert fd == pytest.approx(fit.objective(x)[1] @ u, abs=1e-7)


def test_episode_censoring():
    from molecular_report import events

    result = events([{1}, {1, 2}, {2}, {3}])
    assert result == {
        "completed": 1,
        "left": 1,
        "right": 1,
        "p50_p95_max_fs": [50.0, 50.0, 50.0],
    }
