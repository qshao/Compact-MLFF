"""Matched acquisition after training-only physical model selection."""

import sys
import time

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from compact_mlff.physics.projection import ridge_map
from compact_mlff.study.storage import read, sha256, write

from .auto_physics import ROOT, load
from .auto_search import optimize, report, source, target, target_indices
from .curve_fit import folds
from .refine import ROOT as PRIOR
from .refine import descriptor, field


def refit(X, y, ids, ridge):
    B = X[ids].reshape(-1, *X.shape[-2:])
    labels = y[ids].reshape(-1, X.shape[-2], 1)
    w, b = ridge_map(B, labels, ridge)
    return w[:, 0], b[0]


def committee(X, y, ids, groups, ridge, sites):
    split = folds(groups[ids])
    weights = []
    risk = np.empty(len(ids))
    for k in np.unique(split):
        w, _ = refit(X, y, ids[split != k], ridge)
        weights.append(w)
        test = ids[split == k]
        err = X[test, :, 1:] @ w - y[test, :, 1:]
        risk[split == k] = np.linalg.norm(err.reshape(len(test), -1, 3), axis=2).max(1)
    pred = X[:, :, 1:] @ np.stack(weights, axis=1)
    spread = pred.std(-1)
    uncertainty = spread.max(axis=(1, 2))
    response = None
    if sites is not None:
        delta = (pred[:, 1] - pred[:, 0]).reshape(len(X), -1, 3, len(weights))
        response = np.linalg.norm(delta[np.arange(len(X)), sites].std(-1), axis=1)
    return uncertainty, response, risk


def acquire(method, X, y, idx, pool, groups, ridge, sites, dist, order, cost):
    selected = list(idx)
    if method != "original_order":
        u, response, risk = committee(X, y, idx, groups, ridge, sites)
        near = dist[:, idx].argsort(1)[:, :5]
        error = risk[near[:, :3]].mean(1)
        estimate = np.median(cost[idx][near], axis=1)
    for j in range(8 // X.shape[1]):
        ids = np.setdiff1d(pool, selected)
        if method == "original_order":
            chosen = min(
                ids,
                key=lambda i: (
                    np.sum(groups[selected] == groups[i]),
                    order[i],
                    groups[i],
                ),
            )
        elif method == "uncertainty":
            chosen = ids[u[ids].argmax()]
        else:
            novelty = dist[np.ix_(ids, selected)].min(1)
            merit = 2 * rankdata(u[ids]) + rankdata(novelty) + rankdata(error[ids])
            if response is not None:
                merit += rankdata(response[ids]) * (3 if j == 0 else 1)
            if method == "cost":
                merit /= np.clip(estimate[ids] / np.median(cost[idx]), 0.8, 1.25)
            chosen = ids[merit.argmax()]
        selected.append(int(chosen))
    return np.array(selected)


def evaluate(name, X, y, idx, test, fit, sites, cost, C, groups):
    w, b = refit(X, y, idx, fit["ridge"])
    d = X[test] @ w - y[test]
    d[:, :, 0] += b
    probes = np.concatenate([C[g] for g in np.unique(groups[idx])])
    cols = target_indices(name, fit["mode"], fit["decay"])
    sep = (
        probes[:, : len(w)] @ w
        + probes[:, 702:][:, cols] @ np.r_[1.0, fit["amplitudes"]]
    )
    return {
        **report(d.reshape(-1, d.shape[-1]), None if sites is None else sites[test]),
        "labels": len(idx) * X.shape[1],
        "seconds": float(cost[idx].sum()),
        "units": idx.tolist(),
        "min_contact": float(sep.min()),
    }


def run(name):
    root = ROOT / name
    while not (root / "search/complete.json").exists():
        time.sleep(30)
    data, X, T, C = load(name)
    size = 2 if name == "mgcl2" else 1
    skip = 16 if size == 2 else 46
    data, X, T = data[skip:], X[skip:], T[skip:]
    prior = PRIOR / name / "plan.json"
    meta = read(prior)
    if meta["inputs"]["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Different candidate pool")
    folder = root / "acquire"
    write(
        folder / "plan.json",
        {
            "source": source(),
            "selector": sha256(__file__),
            "pool": sha256(prior),
            "inputs": sha256(root / "ready.json"),
        },
    )
    groups = np.array([int(a.info["group_id"]) for a in data[::size]])
    sites = np.array([int(a.info["site"]) for a in data[::size]]) if size == 2 else None
    order = np.array(meta["order"])
    cost = np.array(meta["cost"])
    features = np.stack([descriptor(a) for a in data]).reshape(len(groups), -1)
    fields = np.stack([field(a) for a in data]).reshape(len(groups), size, -1, 3)
    features = np.c_[
        features,
        np.percentile(np.linalg.norm(fields, axis=3), [50, 95, 100], axis=(1, 2)).T,
    ]
    if sites is not None:
        features = np.c_[
            features,
            np.linalg.norm(
                (fields[:, 1] - fields[:, 0])[np.arange(len(groups)), sites], axis=1
            ),
        ]
    receipts = {}
    for i, held in enumerate(np.array_split(np.unique(groups), 3)):
        pool = np.flatnonzero(~np.isin(groups, held))
        test = np.flatnonzero(np.isin(groups, held))
        z = features / features[pool].std(0).clip(0.01)
        dist = cdist(z, z)
        for seed in (71, 82, 93):
            path = folder / f"{i}-{seed}.json"
            if not path.exists():
                rng = np.random.default_rng(seed)
                start = rng.choice(pool, 32 // size, replace=False)
                subset = (start[:, None] * size + np.arange(size)).ravel()
                tuning = optimize(
                    name,
                    X[subset],
                    T[subset],
                    np.repeat(groups[start], size),
                    C,
                    None if sites is None else sites[start],
                )
                fit = tuning["fit"]
                A = X[:, :, : fit["width"]].reshape(
                    len(groups), size, X.shape[1], fit["width"]
                )
                y = target(name, T, fit).reshape(A.shape[:-1])
                paths = {}
                for method in (
                    "random",
                    "original_order",
                    "uncertainty",
                    "response_diversity",
                    "cost",
                ):
                    idx = start.copy()
                    for _ in range(4):
                        if method == "random":
                            idx = np.r_[
                                idx,
                                rng.choice(
                                    np.setdiff1d(pool, idx), 8 // size, replace=False
                                ),
                            ]
                        else:
                            idx = acquire(
                                method,
                                A,
                                y,
                                idx,
                                pool,
                                groups,
                                fit["ridge"],
                                sites,
                                dist,
                                order,
                                cost,
                            )
                    if (
                        len(np.unique(idx)) != 64 // size
                        or not np.isin(idx, pool).all()
                    ):
                        raise ValueError("Invalid split")
                    paths[method] = idx
                rows = {}
                for method, idx in paths.items():
                    limited = idx[np.cumsum(cost[idx]) <= meta["limit"]]
                    if len(limited) < len(start):
                        raise ValueError("Time budget below initialization")
                    rows[method] = {
                        key: evaluate(
                            name, A, y, ids, test, fit, sites, cost, C, groups
                        )
                        for key, ids in (("full", idx), ("limited", limited))
                    }
                write(
                    path,
                    {
                        "start": start.tolist(),
                        "held": held.tolist(),
                        "tuning": tuning,
                        "results": rows,
                    },
                )
                print(name, i, seed, fit["mode"], fit["width"], flush=True)
            receipts[path.name] = sha256(path)
    write(
        folder / "complete.json",
        {"files": receipts, "plan": sha256(folder / "plan.json")},
    )


if __name__ == "__main__":
    run(sys.argv[1])
