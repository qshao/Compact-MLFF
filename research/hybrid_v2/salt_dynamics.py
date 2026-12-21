"""Matched 100-step MS4 diagnostic for angular control and dipole variants."""

import time

import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ion_model import graph

from .salts_v2 import MG, OUT, batch, read, restore, sha256, write


def trial(a, fit):
    a = a.copy()
    m = restore(4, fit, a)

    def calculate(b):
        e, f = m.predict(graph(b, MG))
        if not np.isfinite(float(e)) or not np.isfinite(f.numpy()).all():
            raise ValueError("Nonfinite output")
        return float(e), f.numpy()

    d = a.get_all_distances(mic=True)
    i, j = np.unravel_index(
        np.where(a.numbers[:, None] != a.numbers[None, :], d, np.inf).argmin(), d.shape
    )
    u = a.get_distance(i, j, mic=True, vector=True) / d[i, j]
    path = []
    for r in np.linspace(d[i, j], 1.65, 7):
        b = a.copy()
        b.positions[j] += (r - d[i, j]) * u
        _, f = calculate(b)
        path.append([float(r), float(f[j] @ u)])
    mass = a.get_masses()[:, None]
    p = a.get_momenta()
    e, f = calculate(a)
    e0 = e + 0.5 * (p * p / mass).sum()
    dt = units.fs
    elapsed = []
    drift = []
    shortest = np.inf
    for _ in range(100):
        start = time.perf_counter()
        p += 0.5 * dt * f
        a.positions += dt * p / mass
        e, f = calculate(a)
        p += 0.5 * dt * f
        elapsed.append(time.perf_counter() - start)
        drift.append(float(1000 * (e + 0.5 * (p * p / mass).sum() - e0) / len(a)))
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        shortest = min(shortest, float(d.min()))
        if shortest < 1.4 or abs(drift[-1]) > 2:
            break
    return {
        "contact": path,
        "min_A": shortest,
        "drift_meV_atom": drift,
        "ms_step": float(np.median(elapsed) * 1000),
        "stable": len(drift) == 100
        and shortest >= 1.4
        and max(map(abs, drift)) <= 2
        and path[-1][1] > 0,
    }


def run():
    results = read(OUT / "results.json")
    fits = read(OUT / "freeze.json", results["freeze"])["4"]["fits"]
    a = batch(4, "validation")[0]
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    report = {
        "freeze": results["freeze"],
        "source": sha256(__file__),
        "start": a.info["config_id"],
        "trials": {},
    }
    for k in ("angular_formal", "angular_direct", "angular_two", "angular_three"):
        rec = trial(a, fits[k])
        report["trials"][k] = rec
        print(
            k,
            rec["stable"],
            rec["ms_step"],
            max(map(abs, rec["drift_meV_atom"])),
            flush=True,
        )
    write(OUT / "dynamics.json", report)


if __name__ == "__main__":
    run()
