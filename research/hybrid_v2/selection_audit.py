"""Leave one whole melt out, including during penalty selection."""

import sys
from multiprocessing import get_context

import numpy as np
from ion_fit import RIDGE
from scipy.linalg import solve

from compact_mlff.study.storage import sha256, write

from .curve_data import DATA, HERE, OUT, arrays, train
from .curve_fit import folds, targets
from .pilot import contacts, frames
from .salts_v2 import batch

DEST = OUT / "audit"
BASES = (372, 702)
DRAWS = (20261220, 20261221, 20261222)


def fingerprint(a):
    i, j = np.triu_indices(len(a), 1)
    pairs = np.sort(a.numbers[i] + a.numbers[j])
    d = a.get_all_distances(mic=True)[i, j]
    return (
        np.concatenate(
            [np.sort(d[(a.numbers[i] + a.numbers[j]) == k]) for k in np.unique(pairs)]
        )
        .round(5)
        .tobytes()
    )


def check_split(name, training):
    dev = frames("validation") if name == "nacl" else batch(4, "validation")
    if name == "nacl":
        dev = dev + [a for a, *_ in contacts(dev, "validation")]
    for key in ("config_id", "group_id"):
        if {str(a.info[key]) for a in training} & {str(a.info[key]) for a in dev}:
            raise ValueError("Overlapping groups or IDs")
    if len(set(map(fingerprint, training + dev))) != len(training + dev):
        raise ValueError("Repeated distance signature")
    return len(dev)


def draws(name, groups, held):
    idx = np.flatnonzero(groups != held)
    yield "all", idx
    unit = 2 if name == "mgcl2" else 1
    if unit == 2 and (np.any(idx[::2] % 2) or np.any(idx[1::2] != idx[::2] + 1)):
        raise ValueError("Broken pair")
    for seed in DRAWS:
        order = (
            np.random.default_rng([seed, int(held)])
            .permutation(idx.reshape(-1, unit))
            .ravel()
        )
        for n in (32, 64, 128):
            yield f"{n}-{seed}", order[:n]


# Force Gram matrices are additive. Keep energy rows separate for fold centering.
def gram(X, y, idx):
    A = X[idx, 1:].reshape(-1, X.shape[2])
    return A.T @ A, A.T @ y[idx, 1:].ravel()


def equations(X, y, idx, G, b):
    n = (X.shape[1] - 1) // 3
    E = X[idx, 0]
    z = y[idx, 0]
    ex = E.mean(0)
    ey = z.mean()
    E = E - ex
    H = G + 48 / n * (E.T @ E)
    rhs = b + 48 / n * (E.T @ (z - ey))
    scale = np.sqrt(np.diag(H)).clip(0.01)
    return H / scale[:, None] / scale, rhs / scale, scale, ex, ey


def solution(eq, k, r):
    H, b, scale, ex, ey = eq
    w = solve(H[:k, :k] + r * np.eye(k), b[:k], assume_a="pos") / scale[:k]
    return w, float(ey - ex[:k] @ w)


def tune(X, y, groups, idx):
    n = (X.shape[1] - 1) // 3
    fold = folds(groups[idx])
    masks = [fold == i for i in np.unique(fold)]
    sums = [gram(X, y, idx[m]) for m in masks]
    losses = {k: np.zeros(len(RIDGE)) for k in BASES}

    def combine(keep):
        return tuple(sum(sums[i][j] for i in keep) for j in range(2))

    for i, m in enumerate(masks):
        eq = equations(
            X, y, idx[~m], *combine([j for j in range(len(masks)) if j != i])
        )
        test = idx[m]
        A = X[test]
        for k in BASES:
            ws, offsets = zip(*(solution(eq, k, r) for r in RIDGE), strict=True)
            d = (A[:, :, :k].reshape(-1, k) @ np.stack(ws, axis=1)).reshape(
                len(test), -1, len(RIDGE)
            ) - y[test, :, None]
            d[:, 0] += offsets
            losses[k] += np.mean(d[:, 1:] ** 2, axis=(0, 1)) + 16 * np.mean(
                (d[:, 0] / n) ** 2, axis=0
            )
    full = equations(X, y, idx, *combine(range(len(masks))))
    return {
        k: (RIDGE[loss.argmin()], *solution(full, k, RIDGE[loss.argmin()]))
        for k, loss in losses.items()
    }


def score(d):
    f = d[:, 1:].reshape(-1, 3)
    v = np.linalg.norm(f, axis=1)
    return {
        "rmse": float(np.mean(f * f) ** 0.5),
        "max": float(v.max()),
        "p95": float(np.percentile(v, 95)),
        "energy_meV_atom": float(
            3000 * np.mean(d[:, 0] ** 2) ** 0.5 / (d.shape[1] - 1)
        ),
    }


def one(held):
    name, X, y, groups, natural = STATE
    test = groups == held
    A = X[test]
    result = {}
    for label, idx in draws(name, groups, held):
        rows = {}
        for k, (ridge, w, b) in tune(X, y, groups, idx).items():
            d = A[:, :, :k] @ w - y[test]
            d[:, 0] += b
            rows[str(k)] = {
                "ridge": ridge,
                "all": score(d),
                "natural": score(d[natural[test]]),
            }
        result[label] = {"indices": idx.tolist(), "scores": rows}
    return str(held), {"test": np.flatnonzero(test).tolist(), "results": result}


def run(name):
    global STATE
    data = train(name)
    count = check_split(name, data)
    D, Y = arrays(name, data)
    groups = np.array([int(a.info["group_id"]) for a in data])
    natural = np.array([a.info["variant"] == "original" for a in data])
    y = targets(D, Y)["local" if name == "nacl" else "three"]
    STATE = name, D[:, :, :702], y, groups, natural
    out = {}
    with get_context("fork").Pool(8) as workers:
        for seed, v in workers.imap_unordered(one, np.unique(groups)):
            out[seed] = v
            print(name, seed, len(out), flush=True)
    write(
        DEST / f"{name}.json",
        {
            "source": sha256(__file__),
            "protocol": sha256(HERE / "SELECTION_AUDIT.md"),
            "training": sha256(DATA / name / "train-256.extxyz"),
            "dev_checked": count,
            "natural": np.flatnonzero(natural).tolist(),
            "melts": out,
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
