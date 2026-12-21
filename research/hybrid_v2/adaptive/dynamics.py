"""Equal-horizon sparse switching checks on a training geometry for numerical stability."""

import time

import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from compact_mlff.study.storage import read, sha256, write

from .cache import OUT, train
from .model import AdaptiveHybrid


def check(dt_fs):
    path = OUT / "sparse.json"
    state = OUT / f"state-{dt_fs}.json"
    a = train("mgcl2")[0].copy()
    a.calc = AdaptiveHybrid(path)
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    e0 = a.get_total_energy()
    mass = a.get_masses()[:, None]
    dt = units.fs * dt_fs
    identity = {"model": sha256(path), "code": sha256(__file__), "dt": dt_fs}
    rows = []
    if state.exists():
        rec = read(state)
        if rec["identity"] != identity:
            raise ValueError("Different trajectory")
        rows = rec["rows"]
        a.positions[:] = rec["x"]
        a.set_momenta(rec["p"])
    f = a.get_forces()
    active = a.calc.gate > 0
    while len(rows) < round(40 / dt_fs):
        if rows and (abs(rows[-1]["drift"]) > 2 or rows[-1]["min_A"] < 1.4):
            break
        p = a.get_momenta() + 0.5 * dt * f
        a.positions += dt * p / mass
        f = a.get_forces()
        a.set_momenta(p + 0.5 * dt * f)
        drift = 1000 * (a.get_total_energy() - e0) / len(a)
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        mask = a.calc.gate > 0
        rows.append(
            {
                "drift": float(drift),
                "min_A": float(d.min()),
                "active": int(mask.sum()),
                "transitions": int((mask != active).sum()),
            }
        )
        active = mask
        if len(rows) % 10 == 0 or abs(drift) > 2 or d.min() < 1.4:
            write(
                state,
                {
                    "identity": identity,
                    "x": a.positions.tolist(),
                    "p": a.get_momenta().tolist(),
                    "rows": rows,
                },
                replace=True,
            )
    return {
        "steps": len(rows),
        "dt_fs": dt_fs,
        "peak_meV_atom": max(abs(r["drift"]) for r in rows),
        "min_A": min(r["min_A"] for r in rows),
        "switches": sum(r["transitions"] for r in rows),
        "mean_active": float(np.mean([r["active"] for r in rows])),
    }


if __name__ == "__main__":
    while not (OUT / "results.json").exists():
        time.sleep(10)
    results = [check(dt) for dt in (1.0, 0.5)]
    write(OUT / "nve.json", results)
    print(results)
