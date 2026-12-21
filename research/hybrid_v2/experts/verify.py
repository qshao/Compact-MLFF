"""Validate prediction parity, finite differences and a short NVE path."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..landscape.screen import nve
from . import model
from .model import ExpertHybrid
from .score import OUT, arrays, design


def check(mode):
    path = OUT / f"model-{mode}.json"
    if sha256(path) != results[mode]["model"]:
        raise ValueError("Model mismatch")
    calc = ExpertHybrid(path)
    X, y, *_ = arrays(mode, raw)
    data = raw[0]

    def predict(a):
        a.calc = calc
        return a.get_potential_energy(), a.get_forces()

    diffs = []
    for i in (0, 70, 144, 254, raw[6]["ids"].index("mgcl2-9207-13450-outer")):
        a = data[i].copy()
        a.info.clear()
        e, f = predict(a)
        d = X[i] @ np.r_[calc.fit["weights"], calc.extra] - y[i]
        d[0] += len(a) * calc.fit["offset"]
        actual = np.r_[
            e - data[i].get_potential_energy(), (f - data[i].get_forces()).ravel()
        ]
        np.testing.assert_allclose(d, actual, rtol=1e-7, atol=2e-7)
        diffs.append(float(abs(d - actual).max()))
    direction = np.zeros_like(f)
    direction[42] = a.get_distance(42, 62, mic=True, vector=True)
    direction /= np.linalg.norm(direction)
    h = 1e-5
    a.positions += h * direction
    plus = predict(a)[0]
    a.positions -= 2 * h * direction
    err = abs((plus - predict(a)[0]) / (2 * h) + (direction * f).sum())
    if err > 1e-5 or np.linalg.norm(f.sum(0)) > 1e-7:
        raise ValueError("Gradient")
    folder = OUT / f"nve-{mode}"
    folder.mkdir(exist_ok=True)
    start = data[0].copy()
    start.info.clear()
    result = nve(
        start,
        predict,
        1.0,
        folder,
        {
            "fit": sha256(path),
            "model": sha256(model.__file__),
            "verify": sha256(__file__),
        },
    )
    result.update(contact_gradient=float(err), parity=max(diffs))
    print(mode, result, flush=True)
    return result


if __name__ == "__main__":
    results = read(OUT / "results.json")["models"]
    raw = design()
    with get_context("fork").Pool(5) as pool:
        write(
            OUT / "verify.json",
            dict(zip(results, pool.map(check, results), strict=True)),
        )
