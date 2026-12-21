"""Report all frozen predictions without refitting or searching the independent set."""

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from . import observables
from .plan import OUT, SEEDS


def run():
    d = read(OUT / "evaluation.json")
    frozen = read(OUT / "freeze.json", d["freeze"])
    rows, reference = observables.labels("evaluation")
    files = read(OUT / "predicted.json")
    root = OUT / "predictions"
    identity = read(root / "identity.json", files["identity"])
    if (
        set(files["records"]) != set(frozen["models"])
        or identity["evaluation"] != sha256(OUT / "evaluation.json")
        or frozen["limits"] != observables.LIMITS
    ):
        raise ValueError("Unfrozen analysis")
    reports = {}
    for key, h in frozen["models"].items():
        p = read(root / f"{key}.json", files["records"][key])
        pred = np.asarray(p["values"])
        if (
            p["model"] != h
            or pred.shape != reference.shape
            or p["evaluation"] != identity["evaluation"]
        ):
            raise ValueError("Unpaired predictions")
        error = pred - reference
        report = observables.paired(error, rows)
        by_seed = {}
        for seed in SEEDS:
            select = np.array([r["seed"] == seed for r in rows])
            if select.sum() != 8:
                raise ValueError("Missing records")
            by_seed[str(seed)] = observables.paired(
                error[select], [r for r in rows if r["seed"] == seed]
            )
        report["by_seed"] = by_seed
        report["static_pass"] = all(
            report[k]["passed"] for k in ("ordinary", "targeted")
        )
        reports[key] = report
        print(
            key,
            report["ordinary"]["force_rmse"],
            report["targeted"]["max"],
            report["static_pass"],
        )
    write(
        OUT / "independent.json",
        {
            "code": sha256(__file__),
            "freeze": d["freeze"],
            "labels": sha256(OUT / "evaluation/labels.json"),
            "predictions": sha256(OUT / "predicted.json"),
            "primary": frozen["primary"],
            "reference": frozen["reference"],
            "diagnostic": frozen["diagnostic"],
            "results": reports,
            "ids": [r["id"] for r in rows],
        },
    )


if __name__ == "__main__":
    run()
