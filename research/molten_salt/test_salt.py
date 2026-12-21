import numpy as np
import pytest

from campaign import claim
from pilot import accurate, difference
from salt_common import crystal
from selection import describe, fingerprint, geometry, liquid, select, validation


def sample():
    a = crystal()
    return {"x": a.positions.tolist(), "length": a.cell[0, 0], "T": 1150}


def test_invariants():
    r = sample()
    moved = {**r, "x": (np.array(r["x"]) + r["length"]).tolist()}
    assert fingerprint(moved) == fingerprint(r)
    np.testing.assert_allclose(describe(r), describe(moved), atol=1e-10)
    assert geometry(r)[1].min() == pytest.approx(r["length"] / 4)
    assert liquid([r] * 3)["order"] > 0.99


def test_split():
    r = sample()
    with pytest.raises(ValueError):
        select({"7404-300": r}, 1, [])
    with pytest.raises(ValueError):
        validation({"7401-350": r}, 1)
    train = {
        f"{s}-{k}": {**r, "length": 12.5 + k * 0.0001}
        for s in range(7401, 7404)
        for k in range(10000, 14000, 500)
    }
    first = select(train, 6, ["7401-10000", "7403-10000"])
    assert len(set(first)) == 6
    second = select(train, 12, first, {k: float(i) for i, k in enumerate(first)})
    assert second[:6] == first and len(set(second)) == 12
    with pytest.raises(ValueError):
        select(train, 12, first, {"7404-500": 1.0})


def test_queue(tmp_path):
    p = tmp_path / "claim"
    with claim(p) as ok:
        assert ok
        with claim(p) as other:
            assert not other
    with claim(p) as recovered:
        assert recovered


def test_reference():
    a = {"forces": np.zeros((64, 3)), "energy": 0.0}
    b = {"forces": np.zeros((64, 3)), "energy": 1.0}
    assert accurate(difference(a, b))
    b["forces"][0, 0] = 0.06
    assert not accurate(difference(a, b))


def test_mixture():
    from salts import MATERIALS, inorganic

    cases = [m for m in MATERIALS if m.stage == 3]
    assert len(cases) == 5
    for k, case in enumerate(cases):
        a, q, bonds = inorganic(case, 8303)
        assert sum(q) == 0 and not bonds and len(a) == 64
        assert (a.numbers == 3).sum() == k * 8
        assert (case.split == "reserved_composition") == (k == 2)
    assert {m.name for m in MATERIALS if m.split == "reserved_pair"} == {"bmim-tfsi"}
