"""Checkpoint the exact fixed-cell GPU reference on the first training geometry."""

import sys
import time

import numpy as np
import torch
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from salt_common import lease

from compact_mlff.physics import repulsion_cuda
from compact_mlff.study.storage import read, sha256, write

from ..revisit import model
from .fit import model_path
from .plan import OUT, train


def run(gpu):
    checks = read(OUT / "checks.json")
    f = read(OUT / "freeze.json", checks["freeze"])
    key = f["primary"]
    path = model_path(key)
    if not checks["records"][key]["passed"] or sha256(path) != f["models"][key]:
        raise ValueError("Failed prerequisites")
    identity = [
        checks["freeze"],
        sha256(path),
        sha256(__file__),
        sha256(model.__file__),
        sha256(repulsion_cuda.__file__),
        gpu,
    ]
    a = train("mgcl2")[0].copy()
    a.info.clear()
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    state = OUT / "nve-state.json"
    with lease(gpu):
        a.calc = model.ModularHybrid(path, "cuda", True)
        e0 = a.get_total_energy()
        rows = []
        if state.exists():
            prev = read(state)
            if prev["identity"] != identity or abs(prev["e0"] - e0) > 1e-6:
                raise ValueError("Changed NVE")
            rows = prev["rows"]
            a.positions[:] = prev["x"]
            a.set_momenta(prev["p"])
            e0 = prev["e0"]
        dyn = VelocityVerlet(a, timestep=units.fs)
        force = a.get_forces()
        while len(rows) < 2000 and (
            not rows or (abs(rows[-1][1]) <= 2 and rows[-1][2] >= 1.4)
        ):
            torch.cuda.synchronize()
            start = time.perf_counter()
            force = dyn.step(force)
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            drift = 1000 * (a.get_total_energy() - e0) / len(a)
            d = a.get_all_distances(mic=True)
            np.fill_diagonal(d, np.inf)
            rows.append([ms, float(drift), float(d.min()), float(a.get_temperature())])
            if len(rows) % 50 == 0 or abs(drift) > 2 or d.min() < 1.4:
                write(
                    state,
                    {
                        "identity": identity,
                        "rows": rows,
                        "x": a.positions.tolist(),
                        "p": a.get_momenta().tolist(),
                        "e0": e0,
                    },
                    replace=True,
                )
    v = np.asarray(rows)
    peak = float(abs(v[:, 1]).max())
    minimum = float(v[:, 2].min())
    report = {
        "steps": len(v),
        "primary": key,
        "gpu": gpu,
        "peak_meV_atom": peak,
        "min_A": minimum,
        "median_ms": float(np.median(v[:, 0])),
        "passed": len(v) == 2000 and peak <= 2 and minimum >= 1.4,
        "hash": sha256(state),
    }
    write(OUT / "nve.json", report)
    print(report)


if __name__ == "__main__":
    run(int(sys.argv[1]))
