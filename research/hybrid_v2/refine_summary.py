"""Verify and aggregate MS7/8 replays. Each block and initial draw counts once."""

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .refine import ROOT
from .robustness import ROOT as ROBUST


def summarize(folder):
    manifest = read(folder / "complete.json")
    if set(manifest) != {f"{i}-{s}.json" for i in range(3) for s in (71, 82, 93)}:
        raise ValueError("Incomplete replay")
    rows = [read(folder / key, h) for key, h in sorted(manifest.items())]
    result = {}
    for key in ("full", "limited"):
        means = {}
        for method in rows[0]:
            entries = [r[method][key] for r in rows]
            means[method] = {
                k: float(np.mean([e[k] for e in entries]))
                for k in entries[0]
                if k != "units"
            }
            for baseline in ("random", "original_order"):
                means[method][baseline + "_wins"] = sum(
                    r[method][key]["rmse"] < r[baseline][key]["rmse"] for r in rows
                )
            m = means[method]
            print(
                folder.name,
                key,
                method,
                *[
                    round(m[k], 5)
                    for k in (
                        "labels",
                        "rmse",
                        "p95",
                        "max",
                        "random_wins",
                        "original_order_wins",
                    )
                ],
                round(m.get("response_rmse", 0), 5),
            )
        result[key] = means
    return {"manifest": sha256(folder / "complete.json"), "scores": result}


def report():
    study = {}
    for name in ("nacl", "mgcl2"):
        path = ROBUST / f"{name}.json"
        data = read(path)["results"]
        study[name] = {}
        for arm, r in data.items():
            entry = {k: v for k, v in r.items() if k not in ("fit", "sites", "folds")}
            entry["wins"] = sum(
                f["rmse"] < data["base"]["folds"][i]["rmse"]
                for i, f in r["folds"].items()
            )
            if arm == "base" or (name == "nacl" and arm in ("quarter", "tenth")):
                checks = read(ROBUST / f"{name}-{arm}-checks.json")
                if checks["source"] != sha256(path):
                    raise ValueError("Changed fit")
                entry["checks"] = {
                    k: v for k, v in checks.items() if k not in ("contacts", "checks")
                }
                entry["minimum_by_pair"] = {
                    key: min(x[key][-1] for x in checks["contacts"].values())
                    for key in next(iter(checks["contacts"].values()))
                }
            study[name][arm] = entry
    write(
        ROOT / "summary.json",
        {
            "source": sha256(__file__),
            "robustness": study,
            "selection": {
                name: summarize(ROOT / name)
                for name in ("nacl", "mgcl2", "nacl-quarter")
            },
        },
    )


if __name__ == "__main__":
    report()
