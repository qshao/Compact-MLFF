from pathlib import Path

import numpy as np
import pytest

from ..experts.test_experts import sample
from ..ms8.plan import atoms
from ..switched.model import SwitchedHybrid
from .device import DeviceHybrid
from .metrics import differences, projected, with_response
from .plan import H, design


def test_factorial_geometry():
    a = sample()
    a.info.update(group_id=9201, config_id="mgcl2-9201-12345-original")
    rows = design(a, 0)
    for row in rows:
        b = atoms(row)
        pair = row["pair"]
        k = row["neighbor"]
        s, t = row["signs"]
        assert b.get_distance(*pair, mic=True) == pytest.approx(row["radius"] + s * H)
        delta = b.positions - a.positions
        np.testing.assert_allclose(
            delta[k], t * H * np.array(row["direction"]), atol=1e-14
        )
        np.testing.assert_allclose(delta[pair].sum(0), 0, atol=1e-14)
        assert np.count_nonzero(np.linalg.norm(delta, axis=1)) == 3


def test_response_loss():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20, 10, 3))
    y = rng.normal(size=(20, 10))
    w = rng.normal(size=3)
    e = X @ w - y
    b = e[:, 0].mean()

    def loss(v):
        return 16 * np.sum((v[:, 0] - b) ** 2) + np.sum(v[:, 1:] ** 2)

    def augmented(a):
        return with_response(a[:12], a[12:])

    err = augmented(X) @ w - augmented(y)
    assert err[:, 0].mean() == pytest.approx(b)
    edge = np.concatenate([differences(e[12:], i) for i in (0, 1)])
    assert loss(err) == pytest.approx(
        loss(e) + 16 * np.sum(edge[:, 0] ** 2) + np.sum(edge[:, 1:] ** 2)
    )
    with pytest.raises(ValueError):
        differences(e[:3], 1)


def test_difference_orientation_and_projection():
    x = np.array([0, 1, 2, 4, 0, 1, 2, 4])
    np.testing.assert_array_equal(differences(x, 0), [2, 3, 2, 3])
    np.testing.assert_array_equal(differences(x, 1), [1, 2, 1, 2])
    row = {"pair": [0, 1], "radial": [0, 1, 0]}
    assert projected(np.array([[0, 0, -3, 0, 0, 3, 0]]), [row])[0] == 3


def test_device_equivalence_cpu():
    path = Path(__file__).parents[1] / "switched/evidence/ordered/model-adaptive.json"
    a = sample()
    a.calc = SwitchedHybrid(path)
    e, f = a.get_potential_energy(), a.get_forces()
    a.calc = DeviceHybrid(path, device="cpu")
    np.testing.assert_allclose(a.get_potential_energy(), e, atol=1e-9, rtol=0)
    np.testing.assert_allclose(a.get_forces(), f, atol=1e-9, rtol=0)
