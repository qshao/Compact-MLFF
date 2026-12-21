"""Run ordered variants with two time steps using identical initial states."""

from itertools import product
from multiprocessing import get_context

import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from . import model
from .ordered import MODES, ROOT


def run(item):
    mode, dt = item
    a = train("mgcl2")[0].copy()
    a.info.clear()
    bundle = ROOT / f"model-{mode}.json"
    if read(ROOT / "results.json")[mode]["model"] != sha256(bundle):
        raise ValueError("Fit")
    path = ROOT / f"md-{mode}-{dt}.json"
    identity = [sha256(__file__), sha256(model.__file__), sha256(bundle)]
    a.calc = model.SwitchedHybrid(bundle)
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    e0 = a.get_total_energy()
    rows = []
    if path.exists():
        old = read(path)
        if old["identity"] != identity:
            raise ValueError("Changed path")
        a.positions[:] = old["x"]
        a.set_momenta(old["p"])
        rows = old["rows"]
    dyn = VelocityVerlet(a, timestep=dt * units.fs)
    f = a.get_forces()
    while len(rows) < round(200 / dt) and (
        not rows or (abs(rows[-1][0]) <= 2 and rows[-1][1] >= 1.4)
    ):
        prior = a.calc.gate > 0
        f = dyn.step(f)
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        drift = 1000 * (a.get_total_energy() - e0) / len(a)
        rows.append(
            [
                float(drift),
                float(d.min()),
                int(np.count_nonzero(prior != (a.calc.gate > 0))),
            ]
        )
        if len(rows) % 20 == 0 or abs(drift) > 2 or d.min() < 1.4:
            write(
                path,
                {
                    "identity": identity,
                    "rows": rows,
                    "x": a.positions.tolist(),
                    "p": a.get_momenta().tolist(),
                },
                replace=True,
            )
    v = np.array(rows)
    return {
        "dt": dt,
        "mode": mode,
        "steps": len(v),
        "peak_meV_atom": float(abs(v[:, 0]).max()),
        "min_A": float(v[:, 1].min()),
        "switches": int(v[:, 2].sum()),
        "path": sha256(path),
    }


if __name__ == "__main__":
    with get_context("fork").Pool(8) as pool:
        write(ROOT / "dynamics.json", pool.map(run, product(MODES, [1.0, 0.5])))
