"""Compare real ASE execution against the regression design and time label-free calls."""

import time

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..adaptive.cache import POLICIES
from ..adaptive.model import predict
from .features import BUDGETS, train
from .model import LearnedHybrid
from .prepare import OUT, fetch


def run():
    data = train("mgcl2")
    records = read(OUT / "results.json")
    models = {b: LearnedHybrid(OUT / f"model-{b}.json") for b in BUDGETS}
    idx = [0, 36, 70, 104, 144, 186, 220, 254]
    with fetch("design") as raw:
        X = raw["X"][idx]
        y = raw["y"][idx]
    with fetch("response-4") as raw:
        delta = raw["values"][idx]
        active = raw["active"][idx]
    reg = read(OUT / "reg-4.json")
    timing = {key: [] for key in [*BUDGETS, "light", "coupled8", "sparse"]}
    rng = np.random.default_rng(533)
    for j, index in enumerate([1, *idx]):
        a = data[index].copy()
        a.info.clear()
        assert a.calc is None
        for k in rng.permutation(len(timing)):
            key = list(timing)[k]
            start = time.perf_counter()
            if key in models:
                model = models[key]
                a.calc = model
                e = a.get_potential_energy()
                f = a.get_forces()
            else:
                predict(a, models[20].fit, key, POLICIES.get(key))
            ms = 1000 * (time.perf_counter() - start)
            if j:
                timing[key].append(ms)
            if j and key in models:
                slot = 2 * BUDGETS.index(key) + reg["widths"].index(
                    model.route["width"]
                )
                u = model.route["amplitude"]
                actual = np.r_[
                    e - data[index].get_potential_energy(),
                    (f - data[index].get_forces()).ravel(),
                ]
                expected = (
                    X[j - 1] @ model.fit["weights"]
                    - y[j - 1]
                    + u * delta[j - 1, :, slot]
                )
                expected[0] += len(a) * model.fit["offset"]
                np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=1e-7)
                if (
                    int((model.gate > 0).sum()) != active[j - 1, slot]
                    or sha256(OUT / f"model-{key}.json") != records[str(key)]["model"]
                ):
                    raise ValueError("Wrong fit or routing")
    t = {str(k): v for k, v in timing.items()}
    med = {k: float(np.median(v)) for k, v in t.items()}
    write(
        OUT / "timing.json",
        {"indices": idx, "ms": t, "median": med, "code": sha256(__file__)},
    )
    print(med, flush=True)


if __name__ == "__main__":
    run()
