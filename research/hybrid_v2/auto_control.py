"""Compare pre-existing models and shared-amplitude search on identical outer folds."""

import sys
import time

import numpy as np

from compact_mlff.physics.projection import grouped_path
from compact_mlff.study.storage import read, sha256, write

from .auto_physics import ROOT, load
from .auto_search import report, residuals, target_indices
from .curve_fit import folds
from .robustness import metrics


def shared(r, c):
    # Intersect all feasible half-lines before projecting the scalar minimizer.
    lo, hi = 0.05, 2.0
    for intercept, slope in c:
        if slope > 0:
            lo = max(lo, (0.25 - intercept) / slope)
        elif slope < 0:
            hi = min(hi, (0.25 - intercept) / slope)
        elif intercept < 0.25:
            return None
    if lo > hi:
        return None
    A = r.copy()
    A[:, 0] *= np.sqrt(144 / (r.shape[1] - 1))
    numer = (A[:, :, 0] * A[:, :, 1]).sum()
    denom = (A[:, :, 1] ** 2).sum()
    return float(np.clip(-numer / denom if denom else 1.0, lo, hi))


def run(name):
    data, X, T, C = load(name)
    groups = np.array([int(a.info["group_id"]) for a in data])
    ordinary = np.array([a.info["variant"] == "original" for a in data])
    mode, scale = ("local", 0.25) if name == "nacl" else ("three", 1.0)
    root = ROOT / name
    path = root / "search"
    while not (path / "complete.json").exists():
        time.sleep(20)
    cols = target_indices(name, mode, 7.0)
    fixed = np.stack([T[:, :, cols[0]], T[:, :, cols[1:]].sum(2)], axis=2)
    out = {}
    errors = {k: np.zeros(X.shape[:2]) for k in ("previous", "shared", "selected")}
    split = folds(groups)
    for fold in np.unique(split):
        test = split == fold
        idx = ~test
        r, W, b = grouped_path(X[idx], fixed[idx], folds(groups[idx]), 1e-4)
        probes = np.concatenate([C[g] for g in np.unique(groups[idx])])
        v = probes[:, 702:][:, cols]
        c = probes[:, :702] @ W + np.stack([v[:, 0], v[:, 1:].sum(1)], axis=1)
        amp = shared(r, c)
        f = read(path / f"{fold}.json")
        if f["held"] != np.unique(groups[test]).tolist():
            raise ValueError("Unmatched split")
        errors["selected"][test] = residuals(name, X[test], T[test], f["fit"])
        for key, value in (("previous", scale), ("shared", amp)):
            if value is None:
                continue
            u = np.array([1.0, value])
            errors[key][test] = X[test] @ (W @ u) - fixed[test] @ u
            errors[key][test, 0] += b @ u
        out[str(fold)] = {
            "held": f["held"],
            "amplitude": amp,
            "min_shared": None if amp is None else float((c @ np.r_[1.0, amp]).min()),
            "min_previous": float((c @ np.r_[1.0, scale]).min()),
        }
    sites = (
        np.array([int(a.info["site"]) for a in data[::2]]) if name == "mgcl2" else None
    )
    summary = {}
    for k, d in errors.items():
        if k == "shared" and any(rec["amplitude"] is None for rec in out.values()):
            continue
        v = np.linalg.norm(d[:, 1:].reshape(len(d), -1, 3), axis=2)
        i, j = np.unravel_index(v.argmax(), v.shape)
        a = data[i]
        summary[k] = {
            "ordinary": metrics(d[ordinary]),
            "stress": metrics(d[~ordinary]),
            "all": report(d, sites),
            "worst_id": a.info["config_id"],
            "atom": int(j),
            "species": a[j].symbol,
            "melt_wins": sum(
                int(
                    metrics(d[groups == g])["rmse"]
                    < metrics(errors["previous"][groups == g])["rmse"]
                )
                for g in np.unique(groups)
            ),
        }
    write(
        root / "controls-v2.json",
        {"code": sha256(__file__), "folds": out, "summary": summary},
    )
    print(name, summary, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
