import numpy as np
import pytest
from ase.io import read as load

from .generate import HERE, SYSTEMS, features, pool, stress
from .generation_fit import evaluate, subset
from .salts_v2 import batch, read, sha256
from .verify_salts import compare

ROOT = HERE / "generation"


def test_feature_invariance():
    a = load(ROOT / "candidates.extxyz")
    L = a.cell[0, 0]
    f = features(a.positions, L, a.numbers)
    x = (a.positions[::-1, ::-1] + [0.15, -0.8, 1.1]) % L
    np.testing.assert_allclose(f[::-1], features(x, L, a.numbers[::-1]), atol=1e-10)


def test_forbidden():
    with pytest.raises(ValueError):
        pool("licl-050", "train")
    with pytest.raises(KeyError):
        pool("mgcl2", "test")


def test_candidates():
    p = read(ROOT / "selection.json")
    assert sha256(HERE / "generate.py") == p["source"]
    assert sha256(HERE / "GENERATION.md") == p["protocol"]
    assert sha256(ROOT / "candidates.extxyz") == p["candidates"]
    frames = load(ROOT / "candidates.extxyz", ":")
    natural = {a.info["parent"]: a for a in frames if a.info["variant"] == "natural"}
    assert len(natural) == 21 and len(frames) == 33
    for name in SYSTEMS:
        steps = p["systems"][name]["steps"]
        for method in ("local", "global"):
            assert np.diff(sorted(steps[method])).min() >= 500
            assert set(steps[method][8:]) == {
                a.info["step"]
                for a in natural.values()
                if a.info["system"] == name and a.info[method + "_pick"]
            }
    for a in frames:
        assert a.calc is None and a.info["role"] == "train_candidate"
        if a.info["variant"] == "compressed":
            b = natural[a.info["parent"]]
            assert b.info["local_pick"]
            c = stress(b, 12 if b.info["system"] == "mgcl2" else 3)
            np.testing.assert_allclose(c.positions, a.positions, atol=2e-8, rtol=0)
            assert 1.5 <= a.info["after_A"] < a.info["before_A"]


def test_refit_metrics():
    r = read(ROOT / "results.json")
    frozen = read(ROOT / "freeze.json", r["freeze"])
    p = read(ROOT / "selection.json", frozen["selection"])
    for s in (3, 4):
        train = batch(s, "train")
        for k, v in frozen["fits"][str(s)].items():
            assert v["ids"] == [
                a.info["config_id"] for a in subset(train, p["systems"], k)
            ]
    compare(evaluate(frozen["fits"]), r["metrics"])
