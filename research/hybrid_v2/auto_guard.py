"""Replay ordered acquisitions with constrained model updates."""

import sys

import numpy as np

from compact_mlff.physics import contact_fit
from compact_mlff.study.storage import read, sha256, write

from .auto_physics import ROOT, load
from .auto_search import report, target, target_indices


def run(name):
    root = ROOT / name
    folder = root / "guard-v2"
    source = root / "acquire"
    manifest = read(source / "complete.json")
    write(
        folder / "plan.json",
        {
            "source": sha256(__file__),
            "solver": sha256(contact_fit.__file__),
            "input": sha256(source / "complete.json"),
        },
    )
    data, X, T, C = load(name)
    unit = 1 if name == "nacl" else 2
    skip = 46 if unit == 1 else 16
    data, X, T = data[skip:], X[skip:], T[skip:]
    groups = np.array([int(a.info["group_id"]) for a in data])
    receipts = {}
    for key, h in manifest["files"].items():
        dest = folder / key
        if not dest.exists():
            rec = read(source / key, h)
            fit = rec["tuning"]["fit"]
            width = fit["width"]
            y = target(name, T, fit)
            cols = target_indices(name, fit["mode"], fit["decay"])
            test = np.flatnonzero(np.isin(groups, rec["held"]))
            sites = (
                None
                if unit == 1
                else np.array([int(data[i].info["site"]) for i in test[::2]])
            )
            results = {}
            for method, entries in rec["results"].items():
                rows = {}
                for budget in sorted(
                    {32, 40, 48, 56, 64, entries["limited"]["labels"]}
                ):
                    indices = entries["full"]["units"][: budget // unit]
                    if (
                        indices[: len(rec["start"])] != rec["start"]
                        or len(set(indices)) * unit != budget
                    ):
                        raise ValueError("Invalid path")
                    idx = (np.array(indices)[:, None] * unit + np.arange(unit)).ravel()
                    if np.intersect1d(idx, test).size:
                        raise ValueError("Holdout overlap")
                    P = np.concatenate([C[g] for g in np.unique(groups[idx])])
                    fixed = P[:, 702:][:, cols] @ np.r_[1.0, fit["amplitudes"]]
                    w, b = contact_fit.contact_fit(
                        X[idx, :, :width], y[idx], fit["ridge"], P[:, :width], fixed
                    )
                    row = {"min_contact": float((P[:, :width] @ w + fixed).min())}
                    if budget in (64, entries["limited"]["labels"]):
                        d = X[test, :, :width] @ w - y[test]
                        d[:, 0] += b
                        row.update(report(d, sites))
                    rows[str(budget)] = row
                results[method] = rows
            write(dest, results)
            print(name, key, flush=True)
        receipts[key] = sha256(dest)
    write(folder / "complete.json", receipts)


if __name__ == "__main__":
    run(sys.argv[1])
