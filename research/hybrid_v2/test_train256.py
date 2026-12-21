"""Training expansion safeguards, using only historical training data."""

import numpy as np
import pytest

from .label256 import SEEDS, choose, initial, source


def test_budget():
    for name, unit, count in [("mgcl2", 2, 10), ("nacl", 1, 14)]:
        train = initial(name)
        assert len(train) + len(SEEDS[name]) * unit * count == 256
        assert len({a.info["config_id"] for a in train}) == len(train)
        assert all(a.info["role"] == "train" and a.calc is not None for a in train)
        if unit == 2:
            for a, b in zip(train[::2], train[1::2], strict=True):
                assert a.info["site"] == b.info["site"] and b.info["variant"] == "outer"
        for forbidden in [7404, 7499, 9500]:
            with pytest.raises(ValueError):
                source(name, forbidden)


@pytest.mark.parametrize("name,count", [("nacl", 14), ("mgcl2", 10)])
def test_time_strata(name, count):
    a = initial(name)[0]
    times = np.arange(10050, 20001, 50)
    rng = np.random.default_rng(640)
    rows = [
        {"step": t, "x": a.positions + rng.normal(0, 0.003, a.positions.shape)}
        for t in times
    ]
    selection = times[choose(a, rows, count)]
    assert len(set(selection)) == count
    assert np.diff(np.sort(selection)).min() >= 500
    assert sum(selection < 15000) == count // 2
