"""Blockwise observables for 2 x 2 distance and environment changes."""

import numpy as np


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def differences(x, axis):
    """Return the two parallel edges of each four-corner block."""
    if len(x) % 4 or axis not in (0, 1):
        raise ValueError("Require complete factorial blocks")
    grid = x.reshape(-1, 2, 2, *x.shape[1:])
    return np.diff(grid, axis=1 + axis).reshape(-1, *x.shape[1:])


def with_response(base, new):
    """Append both signed edge differences, with no effect on energy centering."""
    joined = np.concatenate([base, new])
    edges = np.concatenate([differences(new, i) for i in (0, 1)])
    # The synthetic energy rows have mean equal to the real-frame mean.
    # Including both signs preserves the energy intercept exactly.
    positive, negative = edges / np.sqrt(2), -edges / np.sqrt(2)
    for rows in (positive, negative):
        rows[:, 0] += joined[:, 0].mean(0)
    return np.concatenate([joined, positive, negative])


def projected(v, rows):
    forces = v[:, 1:].reshape(len(v), -1, 3)
    return np.array(
        [
            0.5 * (f[r["pair"][1]] - f[r["pair"][0]]) @ r["radial"]
            for f, r in zip(forces, rows, strict=True)
        ]
    )


def metrics(v, rows):
    if len(rows) != len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid predictions")
    pair = projected(v, rows)
    atoms = np.linalg.norm(v[:, 1:].reshape(len(v), -1, 3), axis=2)
    result = {
        "energy_meV_atom": 1000 * rms(v[:, 0]) / atoms.shape[1],
        "force_rmse": rms(v[:, 1:]),
        "p95": float(np.percentile(atoms, 95)),
        "max": float(atoms.max()),
        "pair_rmse": rms(pair),
    }
    for axis, key in enumerate(("radial", "neighbor")):
        dp = differences(pair, axis)
        dv = differences(v, axis)
        result[key] = {
            "pair_change_rmse": rms(dp),
            "pair_change_max": float(abs(dp).max()),
            "energy_change_meV_cell": 1000 * rms(dv[:, 0]),
            "atomic_change_rmse": rms(np.linalg.norm(dv[:, 1:].reshape(-1, 3), axis=1)),
        }
    result["interaction_rmse"] = rms(
        np.diff(differences(pair, 0).reshape(-1, 2), axis=1)
    )
    return result
