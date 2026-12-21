import numpy as np
import pytest
from ion_model import graph

from .salts_v2 import MG, SALT, batch, correction, read, restore, score


def test_splits():
    for stage in (3, 4):
        with pytest.raises(KeyError):
            batch(stage, "test")
        train = batch(stage, "train")
        valid = batch(stage, "validation")
        assert {a.info["group_id"] for a in train}.isdisjoint(
            a.info["group_id"] for a in valid
        )
        assert all(a.info["system"] != "licl-050" for a in train + valid)


@pytest.mark.parametrize("name,steps", [("direct", 0), ("two", 2), ("three", 3)])
def test_polar_energy(name, steps):
    a = batch(4, "train")[0]
    fit = read(SALT / "evidence/ms4/freeze.json")["fits"]["three"]
    m = restore(4, {**fit, "angular": True, "induction": name}, a)
    g = graph(a, MG)
    e, f = m.predict(g)
    base = restore(4, {**fit, "angular": True}, a)
    e0, f0 = base.predict(g)
    np.testing.assert_allclose(
        np.r_[float(e - e0), (f - f0).numpy().ravel()], correction(a, steps), atol=1e-9
    )
    h = 1e-5
    plus, minus = g[0].clone(), g[0].clone()
    plus[0, 0] += h
    minus[0, 0] -= h
    assert abs(float((m(plus, *g[1:]) - m(minus, *g[1:])) / (2 * h) + f[0, 0])) < 1e-5
    with pytest.raises(ValueError):
        m(g[0], g[1] * 1.01, *g[2:])


def test_mixture_offsets():
    fit = read(SALT / "evidence/ms3/freeze.json")["models"]["pooled"]
    valid = batch(3, "validation")
    for name, rec in read(SALT / "evidence/ms3/validation.json").items():
        v = score(
            3, {**fit, "angular": True}, [a for a in valid if a.info["system"] == name]
        )
        for metric in ("rmse", "max", "p95"):
            assert v["all"][metric] == pytest.approx(
                rec["pooled"]["all"][metric], abs=1e-8
            )
        assert v["energy_meV_atom"] == pytest.approx(
            rec["pooled"]["energy_meV_atom"], abs=1e-7
        )
