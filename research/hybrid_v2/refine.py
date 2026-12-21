"""MS8 paired replay using archived order, field changes and historical cost."""

import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from compact_mlff.study.storage import read, sha256, write

from .curve_data import DATA, OUT, arrays, train
from .curve_fit import folds, targets
from .ms8_replay import DEST, descriptor, fit
from .robustness import metrics

ROOT = OUT.parent / "ms8-refine-001"
NEW = ("original_order", "physics", "cost")
LIMIT = {"nacl": 5400, "mgcl2": 9900}


def field(a):
    """Minimum-image formal field proxy at each atom, no dielectric prefactor."""
    x = a.positions
    L = a.cell[0, 0]
    if not np.allclose(a.cell.array, np.eye(3) * L):
        raise ValueError("Expected cubic box")
    v = x[:, None] - x[None, :]
    v -= L * np.rint(v / L)
    r = np.linalg.norm(v, axis=2)
    np.fill_diagonal(r, np.inf)
    q = np.where(a.numbers == 17, -1.0, np.where(a.numbers == 12, 2.0, 1.0))
    return (v * (q / r**3)[:, :, None]).sum(1)


def signals(X, y, idx, groups, sites, dist):
    split = folds(groups[idx])
    risk = np.zeros(len(idx))
    ws = []
    for f in np.unique(split):
        w, _ = fit(X, y, idx[split != f])
        ws.append(w)
        t = idx[split == f]
        err = X[t, :, 1:] @ w - y[t, :, 1:]
        risk[split == f] = np.linalg.norm(err.reshape(len(t), -1, 3), axis=2).max(1)
    pred = X[:, :, 1:] @ np.stack(ws, axis=1)
    spread = np.linalg.norm(pred.std(-1).reshape(len(X), -1, 3), axis=2)
    scores = [
        spread.max(1),
        np.quantile(spread, 0.95, axis=1),
        risk[dist[:, idx].argsort(1)[:, :3]].mean(1),
    ]
    if X.shape[1] == 2:
        diff = (pred[:, 1] - pred[:, 0]).reshape(len(X), -1, 3, len(ws))
        scores.append(np.linalg.norm(diff[np.arange(len(X)), sites].std(-1), axis=1))
    return scores


def select(method, X, y, idx, pool, groups, sites, dist, cost, order, info, n):
    selected = list(idx)
    if method != "original_order":
        signals0 = signals(X, y, idx, groups, sites, dist)
        neighbors = dist[:, idx].argsort(1)[:, :5]
        predicted = np.median(cost[idx][neighbors], axis=1)
    gram = np.eye(info.shape[-1]) * 1e-4 + info[idx].sum(0)
    for _ in range(n):
        ids = np.setdiff1d(pool, selected)
        if method == "original_order":
            pick = min(
                ids,
                key=lambda i: (
                    np.sum(groups[selected] == groups[i]),
                    order[i],
                    groups[i],
                ),
            )
        else:
            gain = np.linalg.slogdet(gram + info[ids])[1]
            novelty = dist[np.ix_(ids, selected)].min(1)
            parts = [s[ids] for s in signals0] + [gain, novelty]
            value = sum(rankdata(v) for v in parts)
            if method == "cost":
                value /= predicted[ids]
            pick = ids[value.argmax()]
        selected.append(int(pick))
        gram += info[pick]
    return np.asarray(selected)


def evaluate(X, y, idx, test, sites, cost):
    w, c = fit(X, y, idx)
    d = X[test] @ w - y[test]
    d[:, :, 0] += c
    result = {
        **metrics(d.reshape(-1, d.shape[-1])),
        "seconds": float(cost[idx].sum()),
        "labels": len(idx) * X.shape[1],
        "units": idx.tolist(),
    }
    if X.shape[1] == 2:
        diff = (d[:, 1, 1:] - d[:, 0, 1:]).reshape(len(test), -1, 3)
        result["response_rmse"] = float(
            np.mean(np.sum(diff[np.arange(len(test)), sites[test]] ** 2, axis=1)) ** 0.5
        )
    return result


def run(name):
    unit = 2 if name == "mgcl2" else 1
    data = train(name)[16 if unit == 2 else 46 :]
    old = DEST / name
    ids = [a.info["config_id"] for a in data]
    plan = read(old / "plan.json")
    if plan["ids"] != ids or plan["data"] != sha256(DATA / name / "manifest.json"):
        raise ValueError("Pilot identities changed")
    D, Y = arrays(name, data)
    X = D[:, :, :702].reshape(-1, unit, D.shape[1], 702)
    y = targets(D, Y)["three" if unit == 2 else "local"].reshape(X.shape[:-1])
    groups = np.array([int(a.info["group_id"]) for a in data[::unit]])
    sites = np.array([int(a.info.get("site", -1)) for a in data[::unit]])
    lookup = {}
    for g in np.unique(groups):
        items = read(DATA.parent / "plans" / f"{g}.json")["items"]
        lookup.update({r["id"]: i // unit for i, r in enumerate(items)})
    order = np.array([lookup[k] for k in ids[::unit]])
    cost = (
        np.array([read(DATA.parent / "done" / f"{key}.json")["seconds"] for key in ids])
        .reshape(-1, unit)
        .sum(1)
    )
    if not np.all(np.isfinite(cost) & (cost > 0)):
        raise ValueError("Invalid timing")
    features = np.stack([descriptor(a) for a in data]).reshape(len(X), -1)
    fields = np.stack([field(a) for a in data]).reshape(len(X), unit, -1, 3)
    features = np.c_[
        features,
        np.percentile(np.linalg.norm(fields, axis=3), [50, 95, 100], axis=(1, 2)).T,
    ]
    if unit == 2:
        delta = (fields[:, 1] - fields[:, 0])[np.arange(len(X)), sites]
        features = np.c_[features, np.linalg.norm(delta, axis=1)]
    projection = np.random.default_rng(20261220).normal(size=(702, 32)) / np.sqrt(32)
    J = (X[:, :, 1:] @ projection).reshape(len(X), -1, 32)
    info = J.transpose(0, 2, 1) @ J
    folder = ROOT / name
    write(
        folder / "plan.json",
        {
            "code": sha256(__file__),
            "pilot": sha256(old / "complete.json"),
            "inputs": plan,
            "cost": cost.tolist(),
            "order": order.tolist(),
            "limit": LIMIT[name],
        },
    )
    previous = read(old / "complete.json")
    for i, held in enumerate(np.array_split(np.unique(groups), 3)):
        test = np.flatnonzero(np.isin(groups, held))
        pool = np.flatnonzero(~np.isin(groups, held))
        z = features / features[pool].std(0).clip(0.01)
        dist = cdist(z, z)
        for seed in (71, 82, 93):
            path = folder / f"{i}-{seed}.json"
            if path.exists():
                continue
            start = np.random.default_rng(seed).choice(pool, 32 // unit, replace=False)
            rows = {}
            for method in ("random", "combined", "uncertainty", "geometry", *NEW):
                if method in NEW:
                    idx = start.copy()
                    for _ in range(4):
                        idx = select(
                            method,
                            X,
                            y,
                            idx,
                            pool,
                            groups,
                            sites,
                            dist,
                            cost,
                            order,
                            info,
                            8 // unit,
                        )
                else:
                    key = f"{i}-{seed}-{method}.json"
                    rec = read(old / key, previous[key])
                    idx = np.array(rec["rows"][-1]["units"])
                if (
                    not np.array_equal(idx[: len(start)], start)
                    or len(np.unique(idx)) != 64 // unit
                    or not np.isin(idx, pool).all()
                ):
                    raise ValueError("Invalid selection")
                full = evaluate(X, y, idx, test, sites, cost)
                if method not in NEW:
                    np.testing.assert_allclose(
                        full["rmse"], rec["rows"][-1]["rmse"], rtol=1e-7
                    )
                subset = idx[np.cumsum(cost[idx]) <= LIMIT[name]]
                rows[method] = {
                    "full": full,
                    "limited": evaluate(X, y, subset, test, sites, cost),
                }
            write(path, rows)
            print(name, i, seed, flush=True)
    write(
        folder / "complete.json",
        {p.name: sha256(p) for p in folder.glob("[0-2]-*.json")},
    )


if __name__ == "__main__":
    run(sys.argv[1])
