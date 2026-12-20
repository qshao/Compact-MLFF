"""Measure agreement of high force and high residual selections on validation."""

import math

import numpy as np
from compact_mlff.study.storage import write

from diagnosis import OUT


def overlap(force, error):
    f = force.ravel()
    e = error.ravel()
    count = math.ceil(0.01 * len(e))
    high = f.argsort()[-count:]
    bad = e.argsort()[-count:]
    return {
        "count": count,
        "overlap": int(len(np.intersect1d(high, bad))),
        "below_force_p75": int((f[bad] < np.percentile(f, 75)).sum()),
        "reference_p75": float(np.percentile(f, 75)),
        "quartile_rmse": [
            float(np.mean(e[g] ** 2 / 3) ** 0.5) for g in np.array_split(f.argsort(), 4)
        ],
    }


if __name__ == "__main__":
    with np.load(OUT / "valid.npz") as d:
        data = overlap(
            np.linalg.norm(d["forces"], axis=2), np.linalg.norm(d["error"], axis=2)
        )
    write("evidence/hybrid/overlap.json", data)
