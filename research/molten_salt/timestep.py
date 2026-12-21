"""Fixed physical-time, identical-start microcanonical NaCl sensitivity check."""

import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from ion_fit import FOLDER, restore
from qualify import evaluate
from salt_common import read, write
from selection import frame, pool


def test(model, a, dt, duration=500):
    a = a.copy()
    h = units.fs * dt
    mass = a.get_masses()[:, None]
    p = a.get_momenta()
    e, f = evaluate(model, a)
    ref = e + 0.5 * (p * p / mass).sum()
    errors = []
    minimum = np.inf
    for _ in range(int(duration / dt)):
        p += 0.5 * h * f
        a.positions += h * p / mass
        e, f = evaluate(model, a)
        p += 0.5 * h * f
        errors.append(1000 * (e + 0.5 * (p * p / mass).sum() - ref) / len(a))
        v = a.positions[None, :, :] - a.positions[:, None, :]
        v -= a.cell[0, 0] * np.rint(v / a.cell[0, 0])
        d = np.linalg.norm(v, axis=2)
        np.fill_diagonal(d, np.inf)
        minimum = min(d.min(), minimum)
        if not np.isfinite(errors[-1]) or minimum < 1.4:
            raise ValueError("Invalid NVE")
    return {
        "dt_fs": dt,
        "steps": len(errors),
        "min_A": float(minimum),
        "peak_meV_atom": float(np.max(np.abs(errors))),
        "rms_meV_atom": float(np.mean(np.square(errors)) ** 0.5),
    }


if __name__ == "__main__":
    rec = read(FOLDER / "freeze.json")
    if not rec["passed"]:
        raise ValueError("Rejected")
    model = restore(read(FOLDER / (rec["arm"] + ".json"), rec["parameters"]))
    a = frame(pool(7401)["7401-15000"])
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(816))
    Stationary(a)
    result = [test(model, a, dt) for dt in (0.5, 1.0, 2.0)]
    print(result)
    write(FOLDER / "timestep.json", result)
