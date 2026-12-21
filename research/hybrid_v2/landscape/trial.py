"""Fixed MgCl2 loss variants on whole-melt development folds, without new labels."""

import numpy as np

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.physics.paired import paired_fit
from compact_mlff.study.storage import read, sha256, write

from ..auto_physics import ROOT
from ..auto_search import target, target_indices
from ..curve_fit import folds
from ..ms8 import refit

OUT = ROOT.parent / "landscape-001"
VARIANTS = {
    "baseline": (0, 0),
    "central32": (32, 0),
    "central256": (256, 0),
    "secant32": (0, 32),
    "combined32": (32, 32),
}


def run():
    name = "mgcl2"
    frames, X, T, P = refit.base(name)
    spec = refit.model(name, "previous")
    groups = np.array([int(a.info["group_id"]) for a in frames])
    split = folds(groups)
    sites = np.array([int(a.info["site"]) for a in frames[::2]])
    dx = displacements(frames)
    for i, site in enumerate(sites):
        a, b = frames[2 * i : 2 * i + 2]
        if (
            a.numbers[site] != 12
            or b.info["site"] != site
            or np.linalg.norm(dx[i, site]) > 1e-6
        ):
            raise ValueError("Invalid Mg center")
    path = ROOT / name
    record = read(path / "ready.json")
    keys = np.concatenate(
        [
            np.repeat(int(g), len(read(path / "probes" / f"{g}.json", h)["rows"]))
            for g, h in record["probes"].items()
        ]
    )
    if len(keys) != len(P) or set(keys) != set(groups):
        raise ValueError("Contact provenance")
    fixed = (
        P[:, 702:][:, target_indices(name, spec["mode"], spec["decay"])]
        @ np.r_[1.0, spec["amplitudes"]]
    )
    y = target(name, T, spec)

    def measure(d, mask):
        p = mask[::2]
        m = landscape(d[:, 1:].reshape(len(d), -1, 3), dx[p], sites[p])
        m.pop("stiffness_errors")
        m["energy_meV_atom"] = float(
            1000 * np.sqrt(np.mean(d[:, 0] ** 2)) / len(frames[0])
        )
        return m

    results = {}
    for key, (r, k) in VARIANTS.items():
        errors = np.full_like(y, np.nan)
        blocks = []
        for f in np.unique(split):
            test = split == f
            train = ~test
            pairs = train[::2]
            probes = np.isin(keys, groups[train])
            if not np.array_equal(train[1::2], pairs) or set(groups[train]) & set(
                groups[test]
            ):
                raise ValueError("Split melt")
            w, b = paired_fit(
                X[train],
                y[train],
                spec["ridge"],
                P[probes, :702],
                fixed[probes],
                sites=sites[pairs],
                displacements=dx[pairs],
                groups=groups[train],
                response=r,
                stiffness=k,
            )
            errors[test] = X[test] @ w - y[test]
            errors[test, 0] += b
            blocks.append(
                {
                    "held": np.unique(groups[test]).tolist(),
                    "min_contact": float((P[probes, :702] @ w + fixed[probes]).min()),
                    "metrics": measure(errors[test], test),
                }
            )
        results[key] = {"folds": blocks, "all": measure(errors, np.ones(len(y), bool))}
        write(OUT / f"{key}.json", results[key])
        print(key, results[key]["all"], flush=True)
    write(
        OUT / "comparison.json",
        {
            "models": results,
            "spec": spec,
            "weights": VARIANTS,
            "source": sha256(__file__),
            "pairs": len(sites),
        },
    )


if __name__ == "__main__":
    run()
