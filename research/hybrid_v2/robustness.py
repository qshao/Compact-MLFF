"""Whole-melt controlled refits for the MS7 error tails."""

import numpy as np

from compact_mlff.study.storage import sha256, write

from .curve_data import DATA, OUT, arrays, train
from .curve_fit import targets
from .selection_audit import equations, gram, score, solution

ROOT = OUT.parent / "ms7-robust-001"
ARMS = {
    "angular": (372, 1.0),
    "base": (702, 1.0),
    "tail": (702, 1.0),
    "quarter": (702, 0.25),
    "tenth": (702, 0.1),
    "no_core": (702, 0.0),
    "coverage": (702, 1.0),
}


def fit(X, y, idx, tail=False):
    G, b = gram(X, y, idx)

    def solve(g, rhs):
        return solution(equations(X, y, idx, g, rhs), X.shape[-1], 1e-4)

    w, c = solve(G, b)
    if tail:
        A = X[idx, 1:].reshape(-1, 3, len(w))
        z = y[idx, 1:].reshape(-1, 3)
        err = np.linalg.norm(A @ w - z, axis=1)
        mask = err >= np.quantile(err, 0.95)
        B = A[mask].reshape(-1, len(w))
        w, c = solve(G + 3 * (B.T @ B), b + 3 * (B.T @ z[mask].ravel()))
    return w, c


def metrics(d):
    v = np.linalg.norm(d[:, 1:].reshape(-1, 3), axis=1)
    return {
        **score(d),
        "p75": float(np.percentile(v, 75)),
        "p99": float(np.percentile(v, 99)),
        "over": int((v > 0.8).sum()),
    }


def sites(data):
    out = []
    for a in data:
        z = a.numbers
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        unlike = z[:, None] != z
        out.append(
            np.stack(
                [
                    np.where(unlike, d, np.inf).min(1),
                    np.where(~unlike, d, np.inf).min(1),
                    np.sum(unlike & (d < (3.5 if 11 in z else 3.15)), axis=1),
                ],
                axis=1,
            )
        )
    return np.stack(out)


def matched(data, features, d, normal):
    errors = np.linalg.norm(d[:, 1:].reshape(len(data), -1, 3), axis=2)
    rows = []
    for i in np.flatnonzero(normal):
        a = data[i]
        for z in np.unique(a.numbers):
            ids = np.flatnonzero(a.numbers == z)
            j = ids[errors[i, ids].argmax()]
            ref = np.setdiff1d(ids, [j])
            rows.append(
                {
                    "id": a.info["config_id"],
                    "species": a[j].symbol,
                    "index": int(j),
                    "error": float(errors[i, j]),
                    "site": features[i, j].tolist(),
                    "others": np.median(features[i, ref], axis=0).tolist(),
                }
            )
    return sorted(rows, key=lambda r: -r["error"])


def run(name):
    data = train(name)
    D, Y = arrays(name, data)
    groups = np.array([int(a.info["group_id"]) for a in data])
    normal = np.array([a.info["variant"] == "original" for a in data])
    geometry = sites(data)
    fixed = targets(D, Y)["local" if name == "nacl" else "three"]
    results = {}
    for arm, (k, scale) in ARMS.items():
        if arm == "coverage" and name != "nacl":
            continue
        X = D[:, :, :k]
        y = fixed + (1 - scale) * D[:, :, 702]
        d = np.zeros_like(y)
        folds = {}
        for held in np.unique(groups):
            test = np.flatnonzero(groups == held)
            idx = np.flatnonzero(groups != held)
            if arm == "coverage":
                idx = idx[normal[idx]]
            w, c = fit(X, y, idx, arm == "tail")
            d[test] = X[test] @ w - y[test]
            d[test, 0] += c
            folds[str(held)] = metrics(d[test[normal[test]]])
        result = {
            "folds": folds,
            "ordinary": metrics(d[normal]),
            "stress": metrics(d[~normal]),
            "equal_melt_rmse": float(
                np.mean([v["rmse"] ** 2 for v in folds.values()]) ** 0.5
            ),
            "sites": matched(data, geometry, d, normal),
        }
        if name == "mgcl2":
            sites_id = [int(a.info["site"]) for a in data[::2]]
            diff = (d[1::2, 1:] - d[::2, 1:]).reshape(len(sites_id), -1, 3)
            result["response"] = float(
                np.mean(np.sum(diff[np.arange(len(sites_id)), sites_id] ** 2, axis=1))
                ** 0.5
            )
        if arm in ("base", "quarter", "tenth"):
            w, c = fit(X, y, np.arange(len(data)))
            result["fit"] = {
                "weights": w.tolist(),
                "offset": c / len(data[0]),
                "core_scale": scale,
            }
        results[arm] = result
        print(
            name,
            arm,
            result["ordinary"],
            result["stress"]["max"],
            result.get("response"),
            flush=True,
        )
    write(
        ROOT / f"{name}.json",
        {
            "source": sha256(__file__),
            "manifest": sha256(DATA / name / "manifest.json"),
            "results": results,
        },
    )


if __name__ == "__main__":
    for system in ("nacl", "mgcl2"):
        run(system)
