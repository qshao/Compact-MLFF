"""Descriptive diagnostics only. Never change models or offsets in this analysis."""

import sys

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..perturb.metrics import projected, rms
from .observables import paired, summary
from .plan import OUT


def diagnostics(v, y, rows, paths, key, base):
    error = v - y
    paired(error, rows)
    signed = projected(v, rows)
    pair_error = projected(error, rows)
    length = np.array([r["before"] - r["after"] for r in rows[::2]])
    secant = (error[1::2, 0] - error[::2, 0]) / length
    atom = np.linalg.norm(error[:, 1:].reshape(-1, 96, 3), axis=2)
    comparator = np.linalg.norm((base - y)[:, 1:].reshape(-1, 96, 3), axis=2)
    grid = np.array([r["forces"][key] for r in paths])
    if [r["id"] for r in paths] != [r["id"] for r in rows[::2]]:
        raise ValueError("Mismatched paths")
    np.testing.assert_allclose(grid[:, [0, -1]].ravel(), signed, atol=1e-6, rtol=0)
    weights = np.array([1] + [4, 2] * 7 + [4, 1])
    integral = length * (grid @ weights) / 48
    mismatch = abs(integral - (v[1::2, 0] - v[::2, 0]))
    slope = np.diff(grid, axis=1) * 16 / length[:, None]
    records = []
    for idx, r in enumerate(rows[1::2]):
        n = 2 * idx + 1
        ratio = atom[n, r["pair"]] @ atom[n, r["pair"]] / (atom[n] @ atom[n])
        worst = int(atom[n].argmax())
        records.append(
            {
                "id": r["id"],
                "seed": r["seed"],
                "worst": worst,
                "species": r["numbers"][worst],
                "selected": worst in r["pair"],
                "max": float(atom[n, worst]),
                "pair_fraction": float(ratio),
                "secant_error": float(secant[idx]),
                "work_mismatch_meV": float(1000 * mismatch[idx]),
                "min_slope": float(slope[idx].min()),
                "slope_change": float(abs(np.diff(slope[idx])).max()),
                "change_error": float(pair_error[n] - pair_error[n - 1]),
            }
        )
    group = np.array([r["seed"] for r in rows])
    omitted = {
        str(seed): summary(error[1::2][group[1::2] != seed])
        for seed in np.unique(group)
    }
    return {
        "records": records,
        "secant_rmse": rms(secant),
        "max_work_mismatch_meV": float(mismatch.max() * 1000),
        "omitted": omitted,
        "decreasing": int((slope.min(1) < -1e-6).sum()),
        "selected_worst": sum(int(r["selected"]) for r in records),
        "mean_pair_fraction": float(np.mean([r["pair_fraction"] for r in records])),
        "max_improved": int((atom[1::2].max(1) < comparator[1::2].max(1) - 1e-8).sum()),
        "force_improved": int(
            (
                np.mean(atom[1::2] ** 2, 1) < np.mean(comparator[1::2] ** 2, 1) - 1e-10
            ).sum()
        ),
    }


def run(stage):
    frozen = read(OUT / "freeze.json")
    paths = OUT / "paths" / stage / "complete.json"
    cases = read(paths)["rows"]
    if stage == "training":
        digest = read(OUT / "fits/plan.json", frozen["plan"])["labels"]

        def prediction(key):
            return np.array(read(OUT / "fits" / key / "oof.json")["predictions"])
    elif stage == "evaluation":
        report = read(OUT / "independent.json")
        digest = report["labels"]
        files = read(OUT / "predicted.json", report["predictions"])["records"]

        def prediction(key):
            return np.array(
                read(OUT / "predictions" / f"{key}.json", files[key])["values"]
            )
    else:
        raise ValueError(stage)
    labels = read(OUT / stage / "labels.json", digest)
    rows = read(OUT / f"{stage}.json", labels["manifest"])["rows"]
    y = np.asarray(labels["values"])
    base = prediction(frozen["reference"])
    results = {
        k: diagnostics(prediction(k), y, rows, cases, k, base) for k in frozen["models"]
    }
    write(
        OUT / stage / "analysis.json",
        {
            "code": sha256(__file__),
            "paths": sha256(paths),
            "labels": digest,
            "results": results,
        },
    )
    print(
        "Max discrepancy (meV)",
        max(m["max_work_mismatch_meV"] for m in results.values()),
    )


if __name__ == "__main__":
    run(sys.argv[1])
