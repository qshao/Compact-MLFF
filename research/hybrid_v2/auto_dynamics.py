"""Screen the frozen full-data search result against the previous research fit."""

import sys
import time

import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from compact_mlff.study.storage import read, sha256, write

from .auto_physics import ROOT, load, predict
from .auto_search import residuals
from .curve_data import HERE
from .robust_checks import moved


def verify(name, fit, a):
    h = 1e-5
    d = a.get_all_distances(mic=True)
    i, j = np.unravel_index(abs(d - 5.8).argmin(), d.shape)
    b, u = moved(a, i, j, 5.8)
    _, f = predict(name, fit, b)
    p, fp = predict(name, fit, moved(a, i, j, 5.8 + h)[0])
    m, fm = predict(name, fit, moved(a, i, j, 5.8 - h)[0])
    crossing = abs((p - m) / (2 * h) + 0.5 * (f[j] - f[i]) @ u)
    # Subtract the large fitted energy origin before differencing.
    model = {**fit, "offset": 0.0}
    direction = np.random.default_rng(19).normal(size=a.positions.shape)
    direction /= np.linalg.norm(direction)
    _, force = predict(name, model, a)
    b = a.copy()
    b.positions[:] = a.positions + h * direction
    e1 = predict(name, model, b)[0]
    b.positions[:] = a.positions - h * direction
    e2 = predict(name, model, b)[0]
    return [
        float(crossing),
        float(abs((e1 - e2) / (2 * h) + (force * direction).sum())),
        float(abs(fp - fm).max()),
    ]


def nve(name, fit, start, folder, steps=2000):
    a = start.copy()
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    p = a.get_momenta()
    mass = a.get_masses()[:, None]
    dt = units.fs
    state = folder / "checkpoint.json"
    times = []
    shortest = 1e6
    peak = 0.0
    done = 0
    e0 = predict(name, fit, a)[0] + 0.5 * (p * p / mass).sum()
    if state.exists():
        rec = read(state)
        a.positions[:] = rec["x"]
        p = np.array(rec["p"])
        peak, shortest, done, times = rec["peak"], rec["min"], rec["done"], rec["times"]
    _, f = predict(name, fit, a)
    while done < steps and peak <= 2 and shortest >= 1.4:
        t = time.perf_counter()
        p += 0.5 * dt * f
        a.positions += dt * p / mass
        e, f = predict(name, fit, a)
        p += 0.5 * dt * f
        times.append(1000 * (time.perf_counter() - t))
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        drift = 1000 * (e + 0.5 * (p * p / mass).sum() - e0) / len(a)
        if not np.isfinite(drift) or not np.isfinite(f).all():
            raise ValueError("Nonfinite trajectory")
        shortest = min(shortest, float(d.min()))
        peak = max(peak, float(abs(drift)))
        done += 1
        if done % 200 == 0:
            write(
                state,
                {
                    "x": a.positions.tolist(),
                    "p": p.tolist(),
                    "done": done,
                    "times": times,
                    "peak": peak,
                    "min": shortest,
                },
                replace=True,
            )
    return {
        "steps": done,
        "peak_meV_atom": peak,
        "min_A": shortest,
        "median_ms": float(np.median(times)),
        "pass": done == steps and peak <= 2 and shortest >= 1.4,
    }


def run(name):
    root = ROOT / name
    while not (root / "search/complete.json").exists():
        time.sleep(30)
    receipt = read(root / "search/complete.json")
    rec = read(root / "search/full.json", receipt["files"]["full.json"])
    fit = rec["fit"]
    data, X, T, _ = load(name)
    old = read(HERE / "refinement" / f"{name}.json")["parameters"]
    previous = {
        **old,
        "system": name,
        "mode": "local" if name == "nacl" else "three",
        "decay": 7.0,
        "amplitudes": [old["core_scale"]] * 3,
    }
    starts = {}
    for a in data:
        if a.info["variant"] == "original":
            starts.setdefault(int(a.info["group_id"]), a)
    folder = root / "screen"
    write(
        folder / "plan.json",
        {
            "code": sha256(__file__),
            "model": receipt["files"]["full.json"],
            "start": data[0].info["config_id"],
            "comparison": sha256(HERE / "refinement" / f"{name}.json"),
        },
    )
    for label, model in (("selected", fit), ("previous", previous)):
        path = folder / f"{label}.json"
        if path.exists():
            continue
        if label == "selected":
            err = residuals(name, X, T, fit)
            for i in (0, 63, 127, 255):
                a = data[i]
                e, f = predict(name, fit, a)
                np.testing.assert_allclose(
                    np.r_[e - a.get_potential_energy(), (f - a.get_forces()).ravel()],
                    err[i],
                    atol=1e-7,
                    rtol=1e-6,
                )
        checks = np.max([verify(name, model, a) for a in starts.values()], axis=0)
        if checks[:2].max() > 1e-4:
            raise ValueError("Derivative gate failed")
        result = {
            "checks": checks.tolist(),
            **nve(name, model, data[0], folder / label),
        }
        write(path, result)
        print(name, label, result, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
