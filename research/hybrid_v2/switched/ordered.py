"""Training-only force-order constraints with an independent grid replay."""

from itertools import product
from multiprocessing import get_context

import numpy as np

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import check_limits
from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.study.storage import read, sha256, write

from ..landscape.assemble import POINT
from . import scan, score
from .score import MODES, OUT, arrays, design

ROOT = OUT / "ordered"


def ordered_rows(P, c):
    """Keep the outer force and replace the inner forces by adjacent differences."""
    if len(c) % 3 or len(P) != len(c):
        raise ValueError("Require complete contact triples")

    def transform(v):
        w = v.copy()
        w[::3] = v[::3] - v[1::3]
        w[1::3] = v[1::3] - v[2::3]
        return w

    return transform(P), transform(c)


def fit(mode):
    data, _, _, _, _, keys, p, *_ = raw[0]
    X, y, P, c = arrays(mode, raw)
    groups = np.array(p["groups"])
    if not np.all(keys.reshape(-1, 3) == keys[::3, None]):
        raise ValueError("Mixed contacts")
    A, bias = ordered_rows(P, c)
    errors = np.full_like(y, np.nan)
    folds = []
    for k in range(5):
        test = np.array(p["split"]) == k
        probes = np.isin(keys, groups[~test])
        if set(groups[test]) & set(groups[~test]):
            raise ValueError("Melt leakage")
        w, b = contact_fit(
            X[~test], y[~test], p["spec"]["ridge"], A[probes], bias[probes]
        )
        path = ROOT / (f"fold-{k}-{mode}.json" if k < 4 else f"model-{mode}.json")
        bundle = read(OUT / path.name)
        bundle["fit"].update(weights=w[:702].tolist(), offset=float(b / len(data[0])))
        bundle["extra"] = w[702:].tolist()
        write(path, bundle)
        if k == 4:
            break
        d = X[test] @ w - y[test]
        d[:, 0] += b
        errors[test] = d
        ordered = A[~probes] @ w + bias[~probes]
        folds.append(
            {
                "held": np.unique(groups[test]).tolist(),
                "model": sha256(path),
                "minimum": float((P[~probes] @ w + c[~probes]).min()),
                "order_min": float(ordered.min()),
                "violations": int((ordered < 0.25 - 1e-5).sum()),
            }
        )
    m = landscape(
        errors[:, 1:].reshape(len(data), -1, 3),
        displacements(data),
        np.array([a.info["site"] for a in data[::2]]),
    )
    m.pop("stiffness_errors")
    m["energy_meV_atom"] = (
        1000 * float(np.mean(errors[:, 0] ** 2) ** 0.5) / len(data[0])
    )
    print(mode, m, folds, flush=True)
    return {
        "all": m,
        "gates": check_limits(m, POINT),
        "folds": folds,
        "model": sha256(path),
    }


if __name__ == "__main__":
    write(
        ROOT / "plan.json",
        {
            "source": sha256(__file__),
            "fit": sha256(score.__file__),
            "scan": sha256(scan.__file__),
            "model": sha256(scan.model.__file__),
            "prior": sha256(OUT / "results.json"),
        },
    )
    raw = design()
    with get_context("fork").Pool(4) as pool:
        results = dict(zip(MODES, pool.map(fit, MODES), strict=True))
    write(ROOT / "results.json", results)
    data, *_, p, _, _, _ = raw[0]
    scan.parents = [
        next(data[i] for i in p["parents"] if int(data[i].info["group_id"]) == g)
        for g in [9209, 9210, 9207, 9204]
    ]
    scan.records = results
    scan.OUT = ROOT
    with get_context("fork").Pool(12) as pool:
        rows = pool.map(scan.job, list(product(MODES, range(4), range(3))), chunksize=1)
    write(ROOT / "scan.json", rows)
