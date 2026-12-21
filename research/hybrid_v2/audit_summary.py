"""Aggregate per-melt results without treating paired atoms as independent."""

import csv

import numpy as np

from compact_mlff.study.storage import read

from .selection_audit import BASES, DEST


def rows(name):
    saved = read(DEST / f"{name}.json")
    records = []
    for seed, melt in saved["melts"].items():
        for kind in ("natural", "all"):
            for budget in ("32", "64", "128", "all"):
                items = [
                    r
                    for label, r in melt["results"].items()
                    if label.split("-")[0] == budget
                ]
                assert len(items) == (1 if budget == "all" else 3)
                for k in BASES:
                    scores = [item["scores"][str(k)][kind] for item in items]
                    records.append(
                        {
                            "system": name,
                            "seed": seed,
                            "variant": kind,
                            "budget": budget,
                            "basis": k,
                            "rmse": float(
                                np.sqrt(np.mean([v["rmse"] ** 2 for v in scores]))
                            ),
                            "worst": max(v["max"] for v in scores),
                        }
                    )
    return records


def run():
    allrows = []
    for name in ("nacl", "mgcl2"):
        records = rows(name)
        allrows.extend(records)
        for kind in ("natural", "all"):
            for budget in ("32", "64", "128", "all"):
                small, big = [
                    np.array(
                        [
                            v["rmse"]
                            for v in records
                            if v["variant"] == kind
                            and v["budget"] == budget
                            and v["basis"] == k
                        ]
                    )
                    for k in BASES
                ]
                print(
                    name,
                    kind,
                    budget,
                    *[round(np.mean(v * v) ** 0.5, 5) for v in (small, big)],
                    "wins",
                    int(sum(big < small)),
                    "range",
                    round(big.min(), 5),
                    round(big.max(), 5),
                    "target",
                    int(sum(big <= 0.05)),
                )
                if budget == "128":
                    half = big
                if budget == "all":
                    print("full wins vs half", int(sum(big < half)))
    with (DEST / "melts.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=allrows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(allrows)
    for seed, p in read(DEST / "contacts.json")["parents"].items():
        for key in ["372", "702"]:
            vals = np.array([v[key]["max"] for v in p["swaps"]])
            print(
                seed,
                key,
                p["n"],
                round(p["base"][key]["max"], 4),
                np.percentile(vals, [0, 50, 100]).round(4),
                sum(vals < p["base"][key]["max"]),
                sum(min(r[key]["separation"]) > 0 for r in p["swaps"]),
            )


if __name__ == "__main__":
    run()
