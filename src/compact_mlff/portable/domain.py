"""Local support from training geometries. These distances are not probabilities."""

import numpy as np
from scipy.spatial import cKDTree

from ..study.chemistry import compatible
from ..study.design import descriptor, neighbors


def fit_domain(frames, cutoff, radius):
    if not frames or not 0 < radius < np.inf or not 0 < cutoff < np.inf:
        raise ValueError("Specify training examples and positive support limits")
    if any(a.info.get("role") != "pool" for a in frames):
        raise ValueError("Use only training pool geometries")
    species = sorted({int(z) for a in frames for z in a.numbers})
    points = np.vstack([descriptor(a, species, cutoff) for a in frames])
    z = np.concatenate([a.numbers for a in frames])
    return dict(
        species=species,
        sizes=sorted({len(a) for a in frames}),
        cutoff=cutoff,
        radius=radius,
        points={str(k): points[z == k].tolist() for k in species},
    )


def assess(a, profile, identity, *, require_interval=False):
    reasons = []
    atoms = []
    if require_interval:
        reasons.append("No validated interval attached")
    if len(a) not in profile["sizes"]:
        reasons.append("Unknown size")
    try:
        if not compatible(a, identity) or set(a.numbers) - set(profile["species"]):
            raise ValueError("Unfamiliar chemistry or boundary")
        x = descriptor(a, profile["species"], profile["cutoff"])
        i, _, _, _ = neighbors(a, profile["cutoff"])
        trees = {int(z): cKDTree(v) for z, v in profile["points"].items()}
        for k, z in enumerate(a.numbers):
            d = float(trees[z].query(x[k])[0])
            atoms.append(
                dict(
                    atom=k,
                    element=a[k].symbol,
                    coordination=int(sum(i == k)),
                    distance=d,
                    outside=d > profile["radius"],
                )
            )
        if any(row["outside"] for row in atoms):
            reasons.append("Unsupported local environment")
    except ValueError as exc:
        reasons.append(str(exc))
    return dict(
        decision="abstain" if reasons else "supported",
        reasons=reasons,
        size=len(a),
        atoms=atoms,
    )
