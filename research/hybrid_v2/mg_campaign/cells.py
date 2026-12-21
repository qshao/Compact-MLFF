"""Deterministic supercell definitions for inference-only scaling diagnostics."""

import numpy as np

from .plan import train

REPEATS = {
    32: (1, 1, 1),
    64: (2, 1, 1),
    128: (2, 2, 1),
    256: (2, 2, 2),
    512: (4, 2, 2),
    1024: (4, 4, 2),
}


def initial(size, displace=True):
    seed = train("mgcl2")[0].copy()
    seed.info.clear()
    a = seed.repeat(REPEATS[size])
    if len(a) != size * 3:
        raise ValueError("Size")
    if displace:
        a.positions += np.random.default_rng(708 + size).normal(
            scale=0.012, size=(len(a), 3)
        )
    a.wrap()
    return a
