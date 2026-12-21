"""Same-session ASE comparisons on identical label-free frames."""

import time

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..routing.model import LearnedHybrid
from ..routing.prepare import fetch as original
from .fit import BASE, BUDGETS, OUT, fetch, train
from .model import NeighborhoodHybrid


def run():
    while not (OUT / "results.json").exists():
        time.sleep(5)
    data = train("mgcl2")
    records = read(OUT / "results.json")
    models = {
        f"shell-{b}": NeighborhoodHybrid(OUT / f"model-{b}.json") for b in BUDGETS
    }
    models.update(
        {f"atom-{b}": LearnedHybrid(BASE / f"model-{b}.json") for b in BUDGETS}
    )
    idx = [0, 36, 70, 104, 144, 186, 220, 254]
    with original("design") as raw:
        X, y = raw["X"][idx], raw["y"][idx]
    with fetch("response-4") as raw:
        delta, gates = raw["v"][idx], raw["gates"][idx]
    reg = read(OUT / "routers.json")["settings"][4]
    timing = {k: [] for k in models}
    rng = np.random.default_rng(788)
    for j, index in enumerate([1, *idx]):
        a = data[index].copy()
        a.info.clear()
        if a.calc is not None:
            raise ValueError("Reference present")
        for key in rng.permutation(list(timing)):
            model = models[key]
            start = time.perf_counter()
            a.calc = model
            e = a.get_potential_energy()
            f = a.get_forces()
            ms = 1000 * (time.perf_counter() - start)
            if j:
                timing[key].append(ms)
            if j and key.startswith("shell"):
                b = model.route["budget"]
                slot = 2 * BUDGETS.index(b) + reg["widths"].index(model.route["width"])
                amp = model.route["amplitude"]
                actual = np.r_[
                    e - data[index].get_potential_energy(),
                    (f - data[index].get_forces()).ravel(),
                ]
                expected = (
                    X[j - 1] @ model.fit["weights"]
                    - y[j - 1]
                    + amp * delta[j - 1, :, slot]
                )
                expected[0] += len(a) * model.fit["offset"]
                np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=1e-7)
                np.testing.assert_allclose(
                    model.gate, gates[j - 1, slot] * (amp > 0), atol=1e-8
                )
                if sha256(OUT / f"model-{b}.json") != records[str(b)]["model"]:
                    raise ValueError("Different fit")
    med = {k: float(np.median(v)) for k, v in timing.items()}
    write(
        OUT / "timing.json",
        {"indices": idx, "ms": timing, "median": med, "code": sha256(__file__)},
    )
    print(med, flush=True)


if __name__ == "__main__":
    run()
