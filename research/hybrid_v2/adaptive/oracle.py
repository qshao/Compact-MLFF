"""Hindsight upper bound on gains from choosing per-atom forces. Never a calculator."""

import numpy as np

from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.physics.projection import ridge_map
from compact_mlff.study.storage import read, write

from ..ionic_response.compare import OUT as SOURCE
from ..ionic_response.compare import folds, load

OUT = SOURCE.parent / "adaptive-001"


def replay(X, Y, P, fixed, keys, groups, spec):
    block = folds(groups)
    errors = {m: np.full_like(y, np.nan) for m, y in Y.items()}
    for f in np.unique(block):
        test = block == f
        probes = np.isin(keys, groups[~test])
        Xf = X[~test]
        W, B = ridge_map(
            Xf, np.stack([y[~test] for y in Y.values()], axis=-1), spec["ridge"]
        )
        for i, (m, y) in enumerate(Y.items()):
            w, b = W[:, i], B[i]
            rows = P[probes]
            constant = fixed[m][probes]
            if np.min(rows @ w + constant) < 0.25:
                w, b = contact_fit(Xf, y[~test], spec["ridge"], rows, constant)
            d = X[test] @ w - y[test]
            d[:, 0] += b
            errors[m][test] = d
        print("Completed", f, flush=True)
    return errors


def stats(v):
    return {
        "rmse": float(np.mean(v * v / 3) ** 0.5),
        "maximum": float(v.max()),
        "p95": float(np.percentile(v, 95)),
        "below_01": float((v <= 0.1).mean()),
    }


def oracle(v, heavy, share):
    benefit = v**2 - heavy**2
    indices = np.argsort(-benefit, axis=1, kind="stable")[:, : int(v.shape[1] * share)]
    apply = np.zeros_like(v, dtype=bool)
    np.put_along_axis(apply, indices, True, axis=1)
    apply &= benefit > 0
    return {**stats(np.where(apply, heavy, v)), "fraction": float(apply.mean())}


def run():
    data, X, Y, P, fixed, keys, spec, _ = load()
    groups = np.array([int(a.info["group_id"]) for a in data])
    D = replay(X, Y, P, fixed, keys, groups, spec)
    v = {
        m: np.linalg.norm(d[:, 1:].reshape(len(d), -1, 3), axis=-1)
        for m, d in D.items()
    }
    ref = read(SOURCE / "results.json")["models"]
    for m, arr in v.items():
        np.testing.assert_allclose(stats(arr)["rmse"], ref[m]["all"]["rmse"], atol=1e-8)
    results = {
        "models": {m: stats(a) for m, a in v.items()},
        "best_of_nine": stats(np.stack(list(v.values())).min(0)),
    }
    for m in ("local", "direct", "three"):
        results[m] = {
            str(f): oracle(v[m], v["coupled8"], f) for f in (0.1, 0.2, 0.5, 1.0)
        }
    write(OUT / "oracle.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    run()
