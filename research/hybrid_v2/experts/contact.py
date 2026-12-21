"""Identify and replay each weakest unseen signed probe with the fold calculator."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..routing.fit import geometries
from .model import ExpertHybrid
from .score import OUT, arrays, contact_fit, design


def check(mode):
    data, _, _, _, _, keys, p, *_ = raw
    X, y, P, c = arrays(mode, raw)
    fold = int(np.argmin([r["unseen_min"] for r in results[mode]["folds"]]))
    train = np.array(p["split"]) != fold
    probes = np.isin(keys, np.array(p["groups"])[train])
    w, b = contact_fit(X[train], y[train], p["spec"]["ridge"], P[probes], c[probes])
    idx = int(np.argmin(np.where(probes, np.inf, P @ w + c)))
    parent = data[p["parents"][idx // 9]]
    a, (i, j, u) = geometries([parent], [0])[1 + idx % 9]
    a.info.clear()
    calc = ExpertHybrid(OUT / f"model-{mode}.json")
    calc.fit.update(weights=w[:702].tolist(), offset=b / len(a))
    calc.extra = w[702:].tolist()
    a.calc = calc
    f = a.get_forces()
    signed = float(u @ (f[j] - f[i]) / 2)
    np.testing.assert_allclose(
        signed, results[mode]["folds"][fold]["unseen_min"], atol=1e-7
    )
    return {
        "parent": parent.info["config_id"],
        "indices": [int(i), int(j)],
        "pair": a[i].symbol + a[j].symbol,
        "distance": float(a.get_distance(i, j, mic=True)),
        "signed": signed,
        "fold": fold,
    }


if __name__ == "__main__":
    results = read(OUT / "results.json")["models"]
    raw = design()
    with get_context("fork").Pool(5) as pool:
        records = dict(zip(results, pool.map(check, results), strict=True))
    print(records)
    write(OUT / "contact.json", {"records": records, "source": sha256(__file__)})
