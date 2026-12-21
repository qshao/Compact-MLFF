import numpy as np
import pytest
from scipy.spatial.distance import cdist

from .ms8_replay import METHODS, evaluate


@pytest.mark.parametrize("unit", [1, 2])
def test_replay(unit):
    rng = np.random.default_rng(33)
    X = rng.normal(size=(100, unit, 10, 6))
    y = rng.normal(size=X.shape[:-1])
    groups = np.arange(100) % 10
    d = cdist(X[:, 0, 0], X[:, 0, 0])
    J = X.reshape(100, -1, 6)
    m = J.transpose(0, 2, 1) @ J

    def replay(method, labels):
        return evaluate(
            "demo",
            71,
            [0, 1],
            method,
            X,
            labels,
            groups,
            d,
            d,
            m,
            np.zeros(100, dtype=int),
        )["rows"]

    for method in METHODS:
        rows = replay(method, y)
        for r in rows:
            assert len(set(r["units"])) * unit == r["budget"]
            assert min(groups[r["units"]]) >= 2
        changed = y.copy()
        changed[groups < 2] += 500
        assert [r["units"] for r in replay(method, changed)] == [
            r["units"] for r in rows
        ]
        changed[:] += 100
        chosen = rows[0]["units"]
        changed[chosen] = y[chosen]
        assert replay(method, changed)[1]["units"] == rows[1]["units"]
