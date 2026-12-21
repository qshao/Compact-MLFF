"""Paired component parity, first-derivative check and interleaved CPU timings."""

import time

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..ionic_response.benchmark import evaluate
from ..ms8 import refit
from .cache import OUT, POLICIES, train
from .model import AdaptiveHybrid, predict


def run():
    data = train("mgcl2")
    path = refit.BASE / "fits/mgcl2/previous-baseline.json"
    fit = read(path, read(path.parent / "freeze.json")["files"][path.name])["fit"]
    names = [*POLICIES, "three", "coupled8"]
    timings = {m: [] for m in names}
    rng = np.random.default_rng(533)
    ids = [0, 36, 70, 104, 144, 186, 220, 254]
    for i in [None, *ids]:
        a = data[i or 0]
        for m in rng.permutation(names):
            start = time.perf_counter()
            e, f, _g = predict(a, fit, m, POLICIES.get(m))
            ms = 1000 * (time.perf_counter() - start)
            if i is None:
                if m not in POLICIES:
                    e0, f0 = evaluate(a, fit, m)
                else:
                    e0, f0 = evaluate(a, fit, "formal")
                    key = a.info["config_id"] + ".json"
                    corr = np.array(
                        read(OUT / "rows" / key)["v"][list(POLICIES).index(m)]
                    )
                    e0 += corr[0]
                    f0 += corr[1:].reshape(-1, 3)
                np.testing.assert_allclose(e - e0, 0, atol=1e-7)
                np.testing.assert_allclose(f, f0, atol=1e-8)
            else:
                timings[m].append(ms)
    print("Timed", flush=True)
    while not (OUT / "results.json").exists():
        time.sleep(10)
    checks = {}
    for m in POLICIES:
        a = data[0].copy()
        a.calc = AdaptiveHybrid(OUT / f"{m}.json")
        f = a.get_forces()
        v = rng.normal(size=f.shape)
        v /= np.linalg.norm(v)
        h = 1e-4
        a.positions += v * h
        plus = a.get_potential_energy()
        a.positions -= 2 * v * h
        minus = a.get_potential_energy()
        err = abs((plus - minus) / (2 * h) + (f * v).sum())
        if err > 1e-5 or np.linalg.norm(f.sum(0)) > 1e-7:
            raise ValueError("Invalid force derivative")
        checks[m] = {
            "gradient_error": float(err),
            "net_force": float(np.linalg.norm(f.sum(0))),
            "fit": sha256(OUT / f"{m}.json"),
        }
    med = {k: float(np.median(v)) for k, v in timings.items()}
    write(
        OUT / "screen.json",
        {
            "indices": ids,
            "ms": timings,
            "median": med,
            "checks": checks,
            "code": sha256(__file__),
        },
    )
    print(med, checks, flush=True)


if __name__ == "__main__":
    run()
