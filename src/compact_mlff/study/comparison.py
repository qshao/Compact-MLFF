"""Shared comparison metrics for frozen predictions."""

from collections import defaultdict

import numpy as np


def metrics(predictions, truth):
    systems = defaultdict(list)
    for row in predictions:
        energy, force = truth[row["id"]]
        de = 1000 * (row["energy"] - energy) / len(force)
        df = 1000 * (np.asarray(row["forces"]) - force)
        if not np.isfinite(de) or not np.isfinite(df).all() or df.shape != np.shape(force):
            raise ValueError("Invalid reference comparison")
        systems[row["system"]].append((de, df))
    result = {}
    for name, rows in systems.items():
        forces = np.concatenate([x[1] for x in rows])
        result[name] = dict(
            count=len(rows),
            energy_meV_atom=float(np.sqrt(np.mean([x[0] ** 2 for x in rows]))),
            force_meV_A=float(np.sqrt(np.mean(forces**2))),
            worst_meV_A=float(abs(forces).max()),
        )
    return result
