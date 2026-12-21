"""Equal-count stress substitutions and nearest-site coverage within NaCl folds."""

import numpy as np
from scipy.spatial import cKDTree

from compact_mlff.study.storage import read, sha256, write

from .curve_data import arrays, train
from .generate import features
from .robustness import ROOT, metrics
from .selection_audit import equations, gram, solution


def run():
    data = train("nacl")
    groups = np.array([int(a.info["group_id"]) for a in data])
    normal = np.array([a.info["variant"] == "original" for a in data])
    z = data[0].numbers
    if not all(np.array_equal(a.numbers, z) for a in data):
        raise ValueError("Mixed atom order")
    feat = np.stack([features(a.positions, a.cell[0, 0], z) for a in data])
    D, Y = arrays("nacl", data)
    y = Y - 0.25 * D[:, :, 702]
    X = D[:, :, :702]
    path = ROOT / "nacl.json"
    ref = read(path)["results"]
    lookup = {a.info["config_id"]: i for i, a in enumerate(data)}
    G, b = gram(X, y, np.arange(len(data)))
    rows = []
    for held in np.unique(groups):
        test = np.flatnonzero(groups == held)
        idx = np.flatnonzero(groups != held)
        gs, bs = gram(X, y, test)
        dist = np.zeros((len(test), len(z)))
        for kind in np.unique(z):
            mask = z == kind
            trainset = feat[idx][:, mask].reshape(-1, feat.shape[-1])
            scale = trainset.std(0).clip(0.05)
            dist[:, mask] = cKDTree(trainset / scale).query(
                feat[test][:, mask] / scale
            )[0]
        for arm in ("base", "quarter"):
            worst = max(
                (r for r in ref[arm]["sites"] if groups[lookup[r["id"]]] == held),
                key=lambda r: r["error"],
            )
            i = list(test).index(lookup[worst["id"]])
            j = worst["index"]
            same = dist[i, z == z[j]]
            rows.append(
                {
                    "melt": int(held),
                    "model": arm,
                    "worst": worst,
                    "percentile": float(np.mean(same <= dist[i, j])),
                }
            )
        extra = idx[~normal[idx]]
        for seed in (0, 71, 82, 93):
            drop = (
                extra
                if seed == 0
                else np.random.default_rng([seed, int(held)]).choice(
                    idx[normal[idx]], len(extra), replace=False
                )
            )
            gd, bd = gram(X, y, drop)
            keep = np.setdiff1d(idx, drop)
            w, c = solution(equations(X, y, keep, G - gs - gd, b - bs - bd), 702, 1e-4)
            d = X[test] @ w - y[test]
            d[:, 0] += c
            row = {
                "melt": int(held),
                "seed": seed,
                "removed": drop.tolist(),
                "normal": metrics(d[normal[test]]),
            }
            if any(~normal[test]):
                row["stress"] = metrics(d[~normal[test]])
            rows.append(row)
        print(int(held), flush=True)
    write(
        ROOT / "coverage.json",
        {"source": sha256(__file__), "input": sha256(path), "rows": rows},
    )


if __name__ == "__main__":
    run()
