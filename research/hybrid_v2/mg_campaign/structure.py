"""Compare both 5 ps production blocks and all three independent terminal states."""

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .plan import OUT, SEEDS

BASE = OUT / "liquid"


def metrics(report):
    blocks = report["blocks"]
    if report["steps"] != 12000 or len(blocks) != 2:
        raise ValueError("Incomplete continuation")
    values = {}
    for key in ("bridge_fraction", "order", "exchange", "T_K"):
        values[key] = float(np.mean([b[key] for b in blocks]))
    values["coordination"] = float(
        np.mean([b["coordination"]["Mg"]["mean"] for b in blocks])
    )
    for s in ("Cl", "Mg"):
        values[f"msd_{s}"] = float(np.mean([b["msd_A2"][s] for b in blocks]))
    return values


def run():
    records = {}
    arrays = {}
    hashes = {}
    for arm in ("hybrid", "mpa"):
        records[arm] = {}
        arrays[arm] = []
        for seed in SEEDS:
            root = BASE / arm / str(seed)
            p = root / "result.json"
            value = read(p)
            if (
                value["input"] != sha256(BASE / f"input-{seed}.data")
                or value["state"] != sha256(root / "state.json")
                or value["seed"] != seed
                or value["arm"] != arm
            ):
                raise ValueError("Unmatched structures")
            hashes[f"{arm}/{seed}"] = sha256(p)
            records[arm][str(seed)] = {
                "passed": value["passed"],
                "minimum": value["minimum"],
                **metrics(value),
            }
            arrays[arm].extend(value["blocks"])
    summary = {}
    for field in ("coordination", "bridge_fraction", "T_K", "msd_Mg", "msd_Cl"):
        a, b = [
            np.array([r[field] for r in records[k].values()]) for k in ("hybrid", "mpa")
        ]
        summary[field] = {
            "hybrid": float(a.mean()),
            "mpa": float(b.mean()),
            "differences": (a - b).tolist(),
            "mean_difference": float((a - b).mean()),
        }
    edges = np.array(arrays["hybrid"][0]["edges_A"])
    if not all(
        np.array_equal(edges, b["edges_A"])
        for blocks in arrays.values()
        for b in blocks
    ):
        raise ValueError("Incompatible bins")
    centers = (edges[:-1] + edges[1:]) / 2
    partials = {}
    for pair in arrays["hybrid"][0]["rdf"]:
        means = {}
        for arm, blocks in arrays.items():
            samples = (
                np.array([b["rdf"][pair] for b in blocks]).reshape(3, 2, -1).mean(1)
            )
            mean = samples.mean(0)
            means[arm] = {
                "mean": mean.tolist(),
                "min": samples.min(0).tolist(),
                "max": samples.max(0).tolist(),
                "peak_A": float(centers[mean.argmax()]),
            }
        means["rmse"] = float(
            np.sqrt(
                np.mean((np.array(means["hybrid"]["mean"]) - means["mpa"]["mean"]) ** 2)
            )
        )
        partials[pair] = means
    write(
        BASE / "summary.json",
        {
            "code": sha256(__file__),
            "hashes": hashes,
            "records": records,
            "summary": summary,
            "centers_A": centers.tolist(),
            "partials": partials,
        },
    )
    print(summary)


if __name__ == "__main__":
    run()
