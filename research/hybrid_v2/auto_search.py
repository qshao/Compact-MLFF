"""Nested training-only comparison of constrained variable projection."""

import sys
from pathlib import Path

import numpy as np

from compact_mlff.physics import projection
from compact_mlff.study.storage import read, sha256, write

from .auto_physics import DECAY, MODES, ROOT, load
from .curve_fit import folds
from .robustness import metrics


def target_indices(name, mode, decay):
    i = len(MODES[name]) + 3 * DECAY.index(decay)
    return [MODES[name].index(mode), i, i + 1, i + 2]


def target(name, T, fit):
    cols = target_indices(name, fit["mode"], fit["decay"])
    return T[:, :, cols] @ np.r_[1.0, fit["amplitudes"]]


def report(d, sites):
    m = metrics(d)
    if sites is not None:
        if len(d) % 2 or len(sites) != len(d) // 2:
            raise ValueError("Broken response pairs")
        diff = (d[1::2, 1:] - d[::2, 1:]).reshape(len(sites), -1, 3)
        m["response"] = float(
            np.mean(np.sum(diff[np.arange(len(sites)), sites] ** 2, axis=1)) ** 0.5
        )
    return m


def score(m):
    return (
        m["rmse"] / 0.05
        + 0.25 * m["energy_meV_atom"] / 5
        + 0.35 * m["p95"] / 0.15
        + 0.35 * m["max"] / 0.5
        + 0.35 * m.get("response", 0) / 0.025
    )


def optimize(
    name, X, T, groups, C, sites=None, widths=(372, 702), penalties=(1e-4, 1e-3)
):
    split = folds(groups)
    if sites is not None and not np.array_equal(groups[::2], groups[1::2]):
        raise ValueError("Split pair")
    probes = np.concatenate([C[g] for g in np.unique(groups)])
    trials = []
    best = None
    for width in widths:
        for ridge in penalties:
            residual, W, b = projection.grouped_path(X[:, :, :width], T, split, ridge)
            contacts = probes[:, :width] @ W + probes[:, 702:]
            for mode in MODES[name]:
                for decay in DECAY:
                    cols = target_indices(name, mode, decay)
                    r = residual[:, :, cols]
                    c = contacts[:, cols]
                    for tail in (1.0, 4.0):
                        params = {
                            "system": name,
                            "width": width,
                            "ridge": ridge,
                            "mode": mode,
                            "decay": decay,
                            "tail": tail,
                        }
                        a = projection.constrained_amplitudes(r, c, tail)
                        if a is None:
                            trials.append({**params, "feasible": False})
                            continue
                        v = np.r_[1.0, a]
                        m = report(r @ v, sites)
                        params["amplitudes"] = a.tolist()
                        item = {
                            **params,
                            "feasible": True,
                            "min_separation": float((c @ v).min()),
                            "metrics": m,
                            "score": score(m),
                        }
                        trials.append(item)
                        rank = (item["score"], width, MODES[name].index(mode))
                        if best is None or rank < best[0]:
                            best = (
                                rank,
                                {
                                    **params,
                                    "weights": (W[:, cols] @ v).tolist(),
                                    "offset": float(b[cols] @ v * 3 / (X.shape[1] - 1)),
                                },
                                len(trials) - 1,
                            )
    if best is None:
        raise ValueError("No physically feasible candidates")
    return {"trials": trials, "fit": best[1], "selected": best[2]}


def residuals(name, X, T, fit):
    d = X[:, :, : fit["width"]] @ fit["weights"] - target(name, T, fit)
    d[:, 0] += fit["offset"] * ((X.shape[1] - 1) // 3)
    return d


def source():
    return {
        p.name: sha256(p)
        for p in (
            Path(__file__),
            Path(projection.__file__),
            Path(__file__).with_name("curve_fit.py"),
            Path(__file__).with_name("robustness.py"),
        )
    }


def run(name):
    data, X, T, C = load(name)
    groups = np.array([int(a.info["group_id"]) for a in data])
    natural = np.array([a.info["variant"] == "original" for a in data])
    folder = ROOT / name / "search"
    plan = {"source": source(), "inputs": sha256(ROOT / name / "ready.json")}
    write(folder / "plan.json", plan)

    def sites(mask):
        if name == "mgcl2":
            return np.array(
                [int(data[i].info["site"]) for i in np.flatnonzero(mask)[::2]]
            )
        return None

    errors = np.zeros(X.shape[:2])
    split = folds(groups)
    files = {}
    for fold in [*np.unique(split), "full"]:
        test = split == fold if fold != "full" else np.zeros(len(X), bool)
        path = folder / f"{fold}.json"
        if not path.exists():
            result = optimize(name, X[~test], T[~test], groups[~test], C, sites(~test))
            result["held"] = np.unique(groups[test]).tolist()
            write(path, result)
        rec = read(path)
        if rec["held"] != np.unique(groups[test]).tolist():
            raise ValueError("Changed fold")
        files[path.name] = sha256(path)
        print(name, fold, rec["trials"][rec["selected"]], flush=True)
        if test.any():
            errors[test] = residuals(name, X[test], T[test], rec["fit"])
    write(
        folder / "complete.json",
        {
            "files": files,
            "plan": sha256(folder / "plan.json"),
            "ordinary": metrics(errors[natural]),
            "stress": metrics(errors[~natural]),
            "all": report(errors, sites(np.ones(len(X), bool))),
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
