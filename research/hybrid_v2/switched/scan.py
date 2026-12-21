"""Compare radial sensitivity and neighbor changes, label free."""

from itertools import product
from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..robust_checks import moved
from ..routing.fit import geometries
from . import model
from .score import MODES, OUT, cache


def job(task):
    mode, fold, slot = task
    path = OUT / f"scan-{mode}-{fold}-{slot}.json"
    if path.exists():
        return read(path)
    p = OUT / f"fold-{fold}-{mode}.json"
    record = records[mode]["folds"][fold]
    if sha256(p) != record["model"]:
        raise ValueError("Wrong bundle")
    calc = model.SwitchedHybrid(p)
    parent = parents[fold]
    if int(parent.info["group_id"]) not in record["held"]:
        raise ValueError("Wrong melt")
    _, (i, j, u) = geometries([parent], [0])[1 + slot * 3]
    rows = []
    for step in range(14):
        r = round(1.45 + 0.05 * step, 3)
        a, _ = moved(parent, i, j, r)
        a.info.clear()
        a.calc = calc
        energy = a.get_potential_energy()
        f = a.get_forces()
        signed = float(u @ (f[j] - f[i]) / 2)
        row = {"r": r, "energy": float(energy), "force": signed}
        if step in (2, 5, 7, 10):
            # Translate the nearest third ion radially relative to the first ion.
            dist = a.get_distances(i, range(len(a)), mic=True, vector=True)
            norm = np.linalg.norm(dist, axis=1)
            norm[[i, j]] = np.inf
            k = int(norm.argmin())
            unit = dist[k] / norm[k]
            env = []
            for sign in (-1, 1):
                b = a.copy()
                b.positions[k] += sign * 0.01 * unit
                b.calc = calc
                delta = b.get_potential_energy() - energy
                force = b.get_forces()
                env.append(
                    [float(delta), float(u @ (force[j] - force[i]) / 2 - signed)]
                )
            row.update(neighbor=k, environment=env)
        rows.append(row)
    force = np.array([v["force"] for v in rows])
    changes = np.array([v["environment"] for v in rows if "environment" in v])
    out = {
        "mode": mode,
        "parent": parent.info["config_id"],
        "pair": parent[i].symbol + parent[j].symbol,
        "indices": [int(i), int(j)],
        "rows": rows,
        "min_to_182": float(force[:8].min()),
        "max_rise": float(np.diff(force[:8]).max()),
        "max_radial_slope": float(abs(np.diff(force) / 0.05).max()),
        "max_env_delta": np.abs(changes).max(axis=(0, 1)).tolist(),
    }
    write(path, out)
    return out


if __name__ == "__main__":
    records = read(OUT / "results.json")["models"]
    data = train("mgcl2")
    protocol = read(cache.ROUTING / "protocol.json")
    if [a.info["config_id"] for a in data] != protocol["ids"]:
        raise ValueError("Frame order")
    parents = [
        next(data[i] for i in protocol["parents"] if int(data[i].info["group_id"]) == g)
        for g in [9209, 9210, 9207, 9204]
    ]
    write(
        OUT / "scan-plan.json",
        {
            "source": sha256(__file__),
            "model": sha256(model.__file__),
            "fits": sha256(OUT / "results.json"),
        },
    )
    with get_context("fork").Pool(12) as pool:
        out = pool.map(job, list(product(MODES, range(4), range(3))), chunksize=1)
    write(OUT / "scan.json", out)
