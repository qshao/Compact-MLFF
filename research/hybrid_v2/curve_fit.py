"""Grouped multi-target ridge paths for nested training sets."""

import sys
from pathlib import Path

import numpy as np
from dataset import errors
from ion_fit import RIDGE
from scipy.linalg import solve

from compact_mlff.study.storage import write

from .curve_data import DATA, HERE, OUT, SIZES, arrays, sha256, tag, train
from .pilot import DROP

WIDTHS = {"radial": 42, "angular": 372, "expanded": 702}


def subsets(name, frames):
    for n in SIZES:
        yield str(n), np.arange(n)
    old = 46 if name == "nacl" else 16
    concentrated = sorted(range(old, 256), key=lambda i: frames[i].info["group_id"])
    yield "cluster128", np.r_[np.arange(old), concentrated[: 128 - old]]
    if name == "nacl":
        yield (
            "ordinary250",
            np.array(
                [i for i, a in enumerate(frames) if a.info["variant"] != "compressed"]
            ),
        )
        yield (
            "contact250",
            np.array(
                [i for i, a in enumerate(frames) if a.info["config_id"] not in DROP]
            ),
        )


def folds(groups):
    ids, counts = np.unique(groups, return_counts=True)
    if len(ids) < 3:
        raise ValueError("Fewer than three melts")
    load = np.zeros(min(4, len(ids)), int)
    assignments = {}
    for j in np.argsort(-counts, kind="stable"):
        index = int(load.argmin())
        assignments[int(ids[j])] = index
        load[index] += counts[j]
    return np.array([assignments[int(g)] for g in groups])


def targets(D, y):
    local = y - D[:, :, 702]
    formal = local - D[:, :, 703]
    out = {"local": local, "formal": formal}
    if D.shape[-1] == 706:
        out.update(direct=formal - D[:, :, 704], three=formal - D[:, :, 705])
    return out


def stats(err):
    n = (err.shape[1] - 1) // 3
    return {
        "energy_meV_atom": float(np.sqrt(np.mean(err[:, 0] ** 2)) * 1000 / n),
        **errors(err[:, 1:].reshape(-1, 3)),
    }


def fit(D, y, groups):
    X = D[:, :, :702]
    n = (X.shape[1] - 1) // 3
    t = targets(D, y)
    Y = np.stack(list(t.values()), axis=-1)
    # Remove the fold-specific energy origin before scaling. Force rows have no intercept.
    split = folds(groups)
    weight = 4 * np.sqrt(3 * n) / n

    def path(mask):
        A = X[mask].copy()
        B = Y[mask].copy()
        ex = A[:, 0].mean(0)
        ey = B[:, 0].mean(0)
        A[:, 0] = (A[:, 0] - ex) * weight
        B[:, 0] = (B[:, 0] - ey) * weight
        A = A.reshape(-1, 702)
        B = B.reshape(len(A), -1)
        scale = np.linalg.norm(A, axis=0).clip(0.01)
        A /= scale
        gram = A.T @ A
        rhs = A.T @ B
        for basis, k in WIDTHS.items():
            for reg in RIDGE:
                w = (
                    solve(gram[:k, :k] + reg * np.eye(k), rhs[:k], assume_a="pos")
                    / scale[:k, None]
                )
                yield basis, reg, w, (ey - ex[:k] @ w) / n

    records = {}
    masks = [split == i for i in np.unique(split)]
    for test in masks:
        held = X[test]
        for basis, reg, w, offset in path(~test):
            residual = held[:, :, : len(w)] @ w - Y[test]
            residual[:, 0] += offset * n
            for i, mode in enumerate(t):
                key = (basis, mode, reg)
                records.setdefault(key, np.empty_like(y))[test] = residual[:, :, i]

    def objective(err):
        return float(
            np.mean(
                [
                    np.mean(err[m, 1:] ** 2) + 16 * np.mean((err[m, 0] / n) ** 2)
                    for m in masks
                ]
            )
        )

    loss = {key: objective(e) for key, e in records.items()}
    best = {
        min(((basis, mode, r) for r in RIDGE), key=loss.get)
        for basis in WIDTHS
        for mode in t
    }
    out = {}
    for basis, reg, w, offset in path(slice(None)):
        for i, mode in enumerate(t):
            key = (basis, mode, reg)
            if key not in best:
                continue
            err = X[:, :, : len(w)] @ w[:, i] - Y[:, :, i]
            err[:, 0] += offset[i] * n
            out[basis + "_" + mode] = {
                "weights": w[:, i].tolist(),
                "offset": float(offset[i]),
                "ridge": reg,
                "train": stats(err),
                "cv": stats(records[key]),
                "cv_loss": loss[key],
            }
    return out, split


def run(name):
    frames = train(name)
    D, y = arrays(name, frames)
    groups = np.array([a.info["group_id"] for a in frames])
    result = {}
    for key, idx in subsets(name, frames):
        fits, split = fit(D[idx], y[idx], groups[idx])
        result[key] = {
            "fits": fits,
            "indices": idx.tolist(),
            "folds": split.tolist(),
            "melts": len(np.unique(groups[idx])),
            "selected": min(fits, key=lambda a: fits[a]["cv_loss"]),
        }
        print(name, key, result[key]["selected"], flush=True)
    write(
        OUT / f"{name}-freeze.json",
        {
            "labels": sha256(DATA / name / "train-256.extxyz"),
            "ids": [a.info["config_id"] for a in frames],
            "design": tag(name),
            "fit": sha256(Path(__file__)),
            "protocol": sha256(HERE / "CURVE_PROTOCOL.md"),
            "runs": result,
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
