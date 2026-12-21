"""Training-only acquisition pilot with fixed penalty and fresh-melt groups."""

import time

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from compact_mlff.study.storage import read, sha256, write

from .curve_data import DATA, arrays, train
from .curve_fit import folds, targets
from .ms7 import MS7
from .selection_audit import equations, gram, score, solution

DEST = MS7.parent / "ms8-replay-001"
METHODS = ("random", "time", "geometry", "uncertainty", "design", "combined")


def descriptor(a):
    d = a.get_all_distances(mic=True)
    z = a.numbers
    return np.concatenate(
        [
            np.percentile(
                np.where((z[None, :] == s) & (d > 0), d, np.inf)[z == t].min(1),
                [0, 25, 50, 75, 100],
            )
            for t in np.unique(z)
            for s in np.unique(z)
        ]
    )


def fit(X, y, idx):
    idx = (idx[:, None] * X.shape[1] + np.arange(X.shape[1])).ravel()
    X = X.reshape(-1, *X.shape[-2:])
    y = y.reshape(-1, y.shape[-1])
    return solution(equations(X, y, idx, *gram(X, y, idx)), X.shape[-1], 1e-4)


def diagnostics(X, y, chosen, groups, dist):
    # Only acquired labels enter the committee and the site-risk proxy.
    split = folds(groups[chosen])
    risk = np.zeros(len(chosen))
    committee = []
    for f in np.unique(split):
        test = split == f
        w, _ = fit(X, y, chosen[~test])
        committee.append(w)
        ids = chosen[test]
        error = X[ids, :, 1:] @ w - y[ids, :, 1:]
        risk[test] = np.linalg.norm(error.reshape(len(ids), -1, 3), axis=2).max(1)
    near = dist[:, chosen].argsort(axis=1)[:, :3]
    spread = np.std(X[:, :, 1:] @ np.stack(committee, axis=1), axis=-1)
    return spread.max(axis=(1, 2)), risk[near].mean(1)


def batch(method, chosen, pool, n, dist, clock, matrices, unc, risk, rng):
    chosen = list(chosen)
    available = np.setdiff1d(pool, chosen)
    if method == "random":
        return rng.choice(available, n, replace=False).tolist()
    info = np.eye(matrices.shape[-1]) * 1e-4 + matrices[chosen].sum(0)
    for _ in range(n):
        idx = np.setdiff1d(pool, chosen)
        if method == "time":
            value = clock[np.ix_(idx, chosen)].min(1)
        elif method == "uncertainty":
            value = unc[idx]
        elif method == "geometry":
            value = dist[np.ix_(idx, chosen)].min(1)
        else:
            value = np.linalg.slogdet(info + matrices[idx])[1]
            if method == "combined":
                value = sum(
                    rankdata(v)
                    for v in (
                        value,
                        unc[idx],
                        risk[idx],
                        dist[np.ix_(idx, chosen)].min(1),
                    )
                )
        best = int(idx[value.argmax()])
        chosen.append(best)
        info += matrices[best]
    return chosen[-n:]


def evaluate(name, seed, held, method, X, y, groups, dist, clock, matrices, sites):
    unit = X.shape[1]
    pool = np.flatnonzero(~np.isin(groups, held))
    test = np.flatnonzero(np.isin(groups, held))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(pool, 32 // unit, replace=False)
    rows = []
    for budget in range(32, 65, 8):
        w, b = fit(X, y, chosen)
        d = X[test] @ w - y[test]
        d[:, :, 0] += b
        v = np.linalg.norm(d[:, :, 1:].reshape(-1, 3), axis=1)
        row = {
            "budget": budget,
            "units": chosen.tolist(),
            **score(d.reshape(-1, d.shape[-1])),
            "p75": float(np.percentile(v, 75)),
            "p99": float(np.percentile(v, 99)),
        }
        if unit == 2:
            diff = (d[:, 1, 1:] - d[:, 0, 1:]).reshape(len(test), -1, 3)
            row["response_rmse"] = float(
                np.mean(np.sum(diff[np.arange(len(test)), sites[test]] ** 2, axis=1))
                ** 0.5
            )
            row["original"] = score(d[:, 0])
        rows.append(row)
        if budget == 64:
            break
        unc = risk = None
        if method in ("uncertainty", "combined"):
            unc, risk = diagnostics(X, y, chosen, groups, dist)
        chosen = np.r_[
            chosen,
            batch(
                method, chosen, pool, 8 // unit, dist, clock, matrices, unc, risk, rng
            ),
        ]
    return {"salt": name, "held": held, "seed": seed, "method": method, "rows": rows}


def run(name):
    unit = 2 if name == "mgcl2" else 1
    data = train(name)[16 if unit == 2 else 46 :]
    D, Y = arrays(name, data)
    X = D[:, :, :702].reshape(-1, unit, D.shape[1], 702)
    y = targets(D, Y)["three" if unit == 2 else "local"].reshape(X.shape[:-1])
    groups = np.array([int(a.info["group_id"]) for a in data[::unit]])
    sites = np.array([int(a.info.get("site", -1)) for a in data[::unit]])
    if unit == 2 and any(
        i < 0 or i >= len(a) or a.numbers[i] != 12
        for i, a in zip(sites, data[::2], strict=True)
    ):
        raise ValueError("Invalid Mg sites")
    times = np.array([int(a.info["config_id"].split("-")[2]) for a in data[::unit]])
    clock = np.where(groups[:, None] == groups, abs(times[:, None] - times), np.inf)
    features = np.stack([descriptor(a) for a in data]).reshape(len(groups), -1)
    dist = cdist(features, features)
    projection = np.random.default_rng(20261220).normal(size=(702, 32)) / np.sqrt(32)
    J = (X[:, :, 1:] @ projection).reshape(len(groups), -1, 32)
    matrices = J.transpose(0, 2, 1) @ J
    identity = {
        "code": sha256(__file__),
        "data": sha256(DATA / name / "manifest.json"),
        "ms7": sha256(MS7 / "complete.json"),
    }
    write(
        DEST / name / "plan.json",
        {**identity, "ids": [a.info["config_id"] for a in data]},
    )
    receipts = {}
    for i, held in enumerate(np.array_split(np.unique(groups), 3)):
        for seed in (71, 82, 93):
            for method in METHODS:
                p = DEST / name / f"{i}-{seed}-{method}.json"
                if not p.exists():
                    write(
                        p,
                        evaluate(
                            name,
                            seed,
                            held.tolist(),
                            method,
                            X,
                            y,
                            groups,
                            dist,
                            clock,
                            matrices,
                            sites,
                        ),
                    )
                receipts[p.name] = sha256(p)
            print(name, i, seed, "complete", flush=True)
    write(DEST / name / "complete.json", receipts)


if __name__ == "__main__":
    print("Waiting for MS7 training audit", flush=True)
    while not (MS7 / "complete.json").exists():
        time.sleep(180)
    for salt in ("nacl", "mgcl2"):
        if sha256(MS7 / f"{salt}.json") != read(MS7 / "complete.json")[salt]:
            raise ValueError("MS7 receipt mismatch")
        run(salt)
    write(
        DEST / "complete.json",
        {s: sha256(DEST / s / "complete.json") for s in ("nacl", "mgcl2")},
    )
