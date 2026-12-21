"""Restartable fixed-cell NVE on an unlabeled seed, one CPU worker per model."""

from multiprocessing import get_context

import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..experts.model import ExpertHybrid
from . import model
from .score import OUT, prior


def calculator(mode):
    folder = prior.OUT if mode == "compression" else OUT
    path = folder / f"model-{mode}.json"
    if sha256(path) != read(folder / "results.json")["models"][mode]["model"]:
        raise ValueError("Changed fit")
    return (ExpertHybrid if mode == "compression" else model.SwitchedHybrid)(
        path
    ), sha256(path)


def run(mode):
    a = train("mgcl2")[0].copy()
    a.info.clear()
    a.calc, digest = calculator(mode)
    path = OUT / f"md-{mode}.json"
    ident = [digest, sha256(model.__file__), sha256(__file__)]
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    p = a.get_momenta()
    mass = a.get_masses()[:, None]

    def total():
        return a.get_potential_energy() + 0.5 * np.sum(p * p / mass)

    e0 = total()
    rows = []
    if path.exists():
        old = read(path)
        if ident != old["identity"]:
            raise ValueError("Trajectory changed")
        rows = old["rows"]
        p = np.array(old["p"])
        a.positions[:] = old["x"]
    f = a.get_forces()
    dt = units.fs
    while len(rows) < 1000 and (
        not rows or (abs(rows[-1][0]) <= 2 and rows[-1][1] >= 1.4)
    ):
        p += 0.5 * dt * f
        a.positions += dt * p / mass
        f = a.get_forces()
        p += 0.5 * dt * f
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        drift = 1000 * (total() - e0) / len(a)
        active = float(np.mean(a.calc.gate > 0)) if hasattr(a.calc, "gate") else 0.0
        rows.append(
            [
                float(drift),
                float(d.min()),
                float(np.linalg.norm(f, axis=1).max()),
                active,
            ]
        )
        if len(rows) % 20 == 0 or abs(drift) > 2 or d.min() < 1.4:
            write(
                path,
                {
                    "identity": ident,
                    "rows": rows,
                    "x": a.positions.tolist(),
                    "p": p.tolist(),
                },
                replace=True,
            )
        if len(rows) % 200 == 0:
            print(mode, len(rows), rows[-1], flush=True)
    v = np.array(rows)
    return {
        "steps": len(v),
        "peak_meV_atom": float(abs(v[:, 0]).max()),
        "min_A": float(v[:, 1].min()),
        "max_force": float(v[:, 2].max()),
        "angular_fraction": float(v[:, 3].mean()),
        "trajectory": sha256(path),
    }


if __name__ == "__main__":
    modes = ["compression", "guarded", "short", "adaptive", "dense"]
    with get_context("fork").Pool(len(modes)) as pool:
        write(
            OUT / "dynamics.json", dict(zip(modes, pool.map(run, modes), strict=True))
        )
