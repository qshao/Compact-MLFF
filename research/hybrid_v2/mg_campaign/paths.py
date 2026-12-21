"""Energy-work consistency and crowding diagnostics on fixed compression paths."""

import sys
from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..revisit import scan
from ..revisit.model import ModularHybrid
from .fit import model_path
from .plan import OUT, atoms, moved


def path_job(task):
    stage, index = task
    first, last = rows[2 * index : 2 * index + 2]
    root = OUT / "paths" / stage
    target = root / f"{index}.json"
    if target.exists():
        return read(target)
    a = atoms(first)
    a.info.clear()
    i, j = first["pair"]
    u = np.asarray(first["radial"])
    k = first["fold"] if stage == "training" else 4
    weights = []
    for key in keys:
        info = records[key]
        digest = info["model"] if k == 4 else info["folds"][k]["model"]
        if k != 4 and first["seed"] not in info["folds"][k]["held"]:
            raise ValueError("Leakage")
        weights.append(scan.vector(read(model_path(key, k), digest)))
    anchor = ModularHybrid(model_path(keys[0], k))
    delta = np.asarray(weights) - weights[0]
    projected = []
    distances = np.linspace(first["before"], first["after"], 17)
    for d in distances:
        b, v = moved(a, i, j, d)
        np.testing.assert_allclose(u, v, atol=1e-10, rtol=0)
        b.calc = anchor
        f = b.get_forces()
        ref = (f[j] - f[i]) @ u / 2
        projected.append(ref + delta @ scan.derivative(b, i, j, u))
    np.testing.assert_allclose(b.positions, last["positions"], atol=1e-8, rtol=0)
    values = np.stack(projected).T
    record = {
        "pair": first["pair"],
        "id": first["id"],
        "grid": distances.tolist(),
        "forces": dict(zip(keys, values.tolist(), strict=True)),
    }
    write(target, record)
    return record


def run(stage):
    global rows, keys, records
    if stage not in ("training", "evaluation"):
        raise ValueError(stage)
    src = OUT / f"{stage}.json"
    rows = read(src)["rows"]
    frozen = read(OUT / "freeze.json")
    records = read(OUT / "fits/results.json", frozen["results"])
    keys = sorted(frozen["models"])
    root = OUT / "paths" / stage
    write(
        root / "identity.json",
        {
            "code": sha256(__file__),
            "scan": sha256(scan.__file__),
            "freeze": sha256(OUT / "freeze.json"),
            "geometry": sha256(src),
        },
    )
    with get_context("fork").Pool(8) as pool:
        records_all = pool.map(path_job, [(stage, j) for j in range(len(rows) // 2)])
    write(
        root / "complete.json",
        {"rows": records_all, "identity": sha256(root / "identity.json")},
    )
    print("Completed", len(records_all), stage, "paths")


if __name__ == "__main__":
    run(sys.argv[1])
