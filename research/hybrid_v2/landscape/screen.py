"""Small-cell CPU development paths and short equal-duration NVE checks."""

import sys

import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.study.storage import read, sha256, write

from ..ms8.information import BASE, collect, frames, refit
from .trial import OUT


def nve(start, predict, dt_fs, folder, identity):
    path = folder / f"nve-{dt_fs}.json"
    a = start.copy()
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    mass = a.get_masses()[:, None]
    p = a.get_momenta()
    dt = dt_fs * units.fs
    e0 = predict(a)[0] + 0.5 * np.sum(p * p / mass)
    rows = []
    if path.exists():
        last = read(path)
        if last["identity"] != identity or last["dt_fs"] != dt_fs:
            raise ValueError("Changed trajectory")
        a.positions[:] = last["x"]
        p = np.array(last["p"])
        rows = last["rows"]
    _, f = predict(a)
    while len(rows) < round(40 / dt_fs) and (
        not rows or (abs(rows[-1]["drift"]) <= 2 and rows[-1]["distance"] >= 1.4)
    ):
        p += 0.5 * dt * f
        a.positions += dt * p / mass
        e, f = predict(a)
        p += 0.5 * dt * f
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        drift = 1000 * (e + 0.5 * np.sum(p * p / mass) - e0) / len(a)
        rows.append(
            {
                "x": a.positions.tolist(),
                "drift": float(drift),
                "distance": float(d.min()),
            }
        )
        if len(rows) % 10 == 0 or abs(drift) > 2 or d.min() < 1.4:
            write(
                path,
                {
                    "rows": rows,
                    "x": a.positions.tolist(),
                    "p": p.tolist(),
                    "identity": identity,
                    "dt_fs": dt_fs,
                },
                replace=True,
            )
    return {
        "dt_fs": dt_fs,
        "steps": len(rows),
        "peak_meV_atom": max(abs(r["drift"]) for r in rows),
        "min_A": min(r["distance"] for r in rows),
    }


def scan(parent, dx, predict):
    length = np.linalg.norm(dx)
    direction = dx / length
    a = parent.copy()

    def point(s):
        a.positions[:] = parent.positions + s * direction
        e, f = predict(a)
        return float(e), float((f * direction).sum()), float(np.linalg.norm(f.sum(0)))

    h = 1e-5
    grid = np.linspace(0, length, 9)
    rows = [point(s) for s in grid]
    check = max(
        abs((point(s + h)[0] - point(s - h)[0]) / (2 * h) + rows[i][1])
        for i, s in enumerate(grid)
        if i in (0, 4, 8)
    )
    e, f, net = np.array(rows).T
    return {
        "length_A": float(length),
        "relative_eV": (e - e[0]).tolist(),
        "projected_force": f.tolist(),
        "peak_net_force": float(net.max()),
        "max_gradient_error": float(check),
        "secants": (-np.diff(f) / np.diff(grid)).tolist(),
    }


def run(name):
    folder = OUT / name
    report = collect.verify(BASE, name)
    data = frames(name, "evaluation", report)
    dx = displacements(data)
    model = BASE / "fits" / name / "automated-baseline.json"
    fit = {**read(model)["fit"], "offset": 0.0}
    identity = {
        "model": sha256(model),
        "source": sha256(__file__),
        "evaluation": sha256(BASE / f"{name}-results.json"),
        "evaluator": sha256(refit.corrected.__code__.co_filename),
    }

    def predict(a):
        return refit.corrected(name, fit, a)

    paths = []
    for i, a in enumerate(data[::2]):
        file = folder / f"path-{i}.json"
        if not file.exists():
            write(
                file,
                {
                    "identity": identity,
                    "id": a.info["config_id"],
                    **scan(a, dx[i], predict),
                },
            )
        rec = read(file)
        if rec["identity"] != identity:
            raise ValueError("Stale path")
        paths.append(rec)
    err = []
    for a in data:
        _, f = predict(a)
        err.append(f - a.get_forces())
    sites = [a.info["site"] for a in data[::2]] if name == "mgcl2" else None
    m = landscape(err, dx, sites)
    baseline = report["results"]["automated"]["models"]["baseline"]
    np.testing.assert_allclose(m["rmse"], baseline["all"]["rmse"], atol=1e-8)
    m["energy_meV_atom"] = baseline["all"]["energy_meV_atom"]
    print(name, m, flush=True)
    trajectories = [nve(data[0], predict, dt, folder, identity) for dt in (1.0, 0.5)]
    write(folder / "screen.json", {"paths": paths, "nve": trajectories, "metrics": m})
    print(name, trajectories, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
