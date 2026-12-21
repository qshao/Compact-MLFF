import numpy as np
import pytest
from ase import Atoms

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import (
    check_limits,
    liquid_profile,
    mechanical_errors,
)
from compact_mlff.physics.paired import paired_fit


@pytest.mark.parametrize("stress", [False, True])
def test_loss_matches_explicit_equations(stress):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(8, 7, 5))
    y = rng.normal(size=(8, 7))
    dx = np.zeros((4, 2, 3))
    dx[:, 1, 0] = 0.2
    design = rng.normal(size=(8, 6, 5))
    target = rng.normal(size=(8, 6))

    def assemble(a, b):
        d = a[1::2] - a[::2]
        pieces = [
            a[:, 1:].reshape(-1, a.shape[-1]),
            np.sqrt(24) * (a[:, 0] - a[:, 0].mean(0)),
            3 * d[:, 1:4].reshape(-1, a.shape[-1]),
            -2 * d[:, 4] / 0.2,
        ]
        if stress:
            pieces.append(4 * b.reshape(-1, a.shape[-1]))
        return np.vstack(pieces)

    X = assemble(x, design)
    Y = assemble(y[:, :, None], target[:, :, None])
    h = X.T @ X
    want = np.linalg.solve(h + 0.001 * np.diag(h.diagonal()), X.T @ Y).ravel()
    w, b = paired_fit(
        x,
        y,
        0.001,
        np.zeros((1, 5)),
        np.ones(1),
        sites=np.zeros(4, int),
        groups=np.repeat([0, 1], 4),
        displacements=dx,
        response=9,
        stiffness=4,
        stress=(design, target, 16) if stress else None,
    )
    np.testing.assert_allclose(w, want, atol=1e-10)
    assert b == pytest.approx(np.mean(y[:, 0] - x[:, 0] @ w))


def test_split_failures():
    kwargs = {"sites": [0], "displacements": np.ones((1, 1, 3)), "groups": [1, 2]}
    args = (np.ones((2, 4, 2)), np.ones((2, 4)), 0.01, np.ones((1, 2)), np.ones(1))
    with pytest.raises(ValueError, match="pair"):
        paired_fit(*args, **kwargs)
    kwargs["groups"] = [1, 1]
    with pytest.raises(ValueError, match="stress"):
        paired_fit(*args, **kwargs, stress=(np.ones(1), np.ones(1), 1))
    with pytest.raises(ValueError, match="Degenerate"):
        landscape(np.ones((2, 1, 3)), np.zeros((1, 1, 3)))


def test_periodic_spring():
    a = Atoms("NaCl", positions=[[9.9, 0, 0], [2, 0, 0]], cell=[10] * 3, pbc=True)
    b = a.copy()
    b.positions[0, 0] = 0.1
    dx = displacements([a, b])
    assert dx[0, 0, 0] == pytest.approx(0.2)
    f = np.zeros((2, 2, 3))
    f[1] = -3 * dx[0]
    m = landscape(f, dx, [0])
    assert m["response"] == pytest.approx(0.6)
    assert m["stiffness_rmse"] == pytest.approx(3)
    b.info["group_id"] = 4
    with pytest.raises(ValueError, match="Mismatched"):
        displacements([a, b])


def test_partial_profile():
    a = Atoms(
        "Na2Cl2",
        positions=[[9.9, 0, 0], [4, 0, 0], [2, 0, 0], [6, 0, 0]],
        cell=[10] * 3,
        pbc=True,
    )
    b = a.copy()
    b.positions[:, 0] += 0.3
    b.wrap()
    m = liquid_profile([a, b], cutoff=2.5, dt_fs=1, bins=10)
    assert m["coordination"]["Na-Cl"] == [0, 0.5, 0.5]
    assert m["msd_A2"]["Na"][-1] == pytest.approx(0)
    assert set(m["rdf"]) == {"Cl-Cl", "Cl-Na", "Na-Na"}
    with pytest.raises(ValueError):
        liquid_profile([a, b], cutoff=7, dt_fs=1)


def test_mechanical_and_missing():
    m = mechanical_errors([[3, 3, 3, 0, 0, 0]], np.zeros((1, 6)))
    assert m["pressure_bias"] == -3
    assert check_limits(m, {"pressure_rmse": 2, "voigt_rmse": 4, "transport": 1}) == {
        "pressure_rmse": "fail",
        "voigt_rmse": "pass",
        "transport": "missing",
    }
