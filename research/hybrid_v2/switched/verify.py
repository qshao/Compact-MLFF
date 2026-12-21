"""Interleaved single-thread CPU inference, force derivatives and parity."""

import time

import numpy as np

from compact_mlff.study.storage import sha256, write

from ..experts import score as prior
from .md import calculator
from .score import MODES, OUT, arrays, design


def run():
    raw = design()
    data = raw[0][0]
    idx = [
        0,
        36,
        70,
        104,
        144,
        186,
        220,
        254,
        raw[0][6]["ids"].index("mgcl2-9207-13450-outer"),
    ]
    models = {m: calculator(m)[0] for m in ("compression", *MODES)}
    timing = {m: [] for m in models}
    expected = {}
    for mode, calc in models.items():
        X, y, *_ = (
            prior.arrays(mode, raw[0]) if mode == "compression" else arrays(mode, raw)
        )
        d = X[idx] @ np.r_[calc.fit["weights"], calc.extra] - y[idx]
        d[:, 0] += len(data[0]) * calc.fit["offset"]
        expected[mode] = d
    rng = np.random.default_rng(782)
    stats = {}
    for k, i in enumerate([1, *idx]):
        for m in rng.permutation(list(models)):
            a = data[i].copy()
            a.info.clear()
            a.calc = models[m]
            t = time.perf_counter()
            e = a.get_potential_energy()
            f = a.get_forces()
            ms = (time.perf_counter() - t) * 1000
            if not k:
                continue
            actual = np.r_[
                e - data[i].get_potential_energy(), (f - data[i].get_forces()).ravel()
            ]
            np.testing.assert_allclose(actual, expected[m][k - 1], atol=2e-7, rtol=1e-7)
            timing[m].append(ms)
            if k == len(idx):
                direction = np.zeros_like(f)
                direction[42] = a.get_distance(42, 62, mic=True, vector=True)
                direction /= np.linalg.norm(direction)
                a.positions += 1e-5 * direction
                plus = a.get_potential_energy()
                a.positions -= 2e-5 * direction
                err = abs(
                    (plus - a.get_potential_energy()) / 2e-5 + np.sum(direction * f)
                )
                if err > 1e-5 or np.linalg.norm(f.sum(0)) > 1e-7:
                    raise ValueError("Derivative")
                stats[str(m)] = {
                    "ms": timing[m],
                    "median_ms": float(np.median(timing[m])),
                    "gradient_error": float(err),
                }
    write(
        OUT / "timing.json",
        {"source": sha256(__file__), "indices": idx, "models": stats},
    )


if __name__ == "__main__":
    run()
