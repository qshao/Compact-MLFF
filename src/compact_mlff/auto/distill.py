"""Create separately identified teacher observations from training parents only."""

import numpy as np
from scipy.spatial import cKDTree
from ..study.design import descriptor
from ..portable.checks import evaluate
from ..science.probes import explore
from ..physics.cache import structure_hash
from .neural import geometry


def reference(f, prior):
    if f.role != "pool":
        raise ValueError("Training requires pool frames")
    a = f.atoms
    return dict(
        id=f.id,
        role=f.role,
        geom=geometry(a, prior),
        energy=a.get_potential_energy(),
        forces=a.get_forces(),
        stress=a.get_stress(voigt=False) if "stress" in a.calc.results else None,
        weight=1.0,
    )


def label(a, teachers, train, prior, p):
    if (
        len(teachers) < 2
        or a.info.get("role") != "proposal"
        or a.calc is not None
        or a.info.get("parent_id") not in {f.id for f in train}
    ):
        raise ValueError(
            "Require unlabeled proposal from an authorized training parent"
        )
    predicted = [evaluate(a, t) for t in teachers]
    forces = np.array([v[1] for v in predicted])
    spread = float(np.linalg.norm(forces.std(0), axis=1).max())
    x = descriptor(a, prior["basis"]["species"], prior["basis"]["cutoff"])
    distance = float(cKDTree(np.vstack([f.x for f in train])).query(x)[0].max())
    eligible = spread <= p["spread_limit"] and distance <= p["distance_limit"]
    w = p["teacher_weight"] / (
        1 + spread / p["spread_limit"] + distance / p["distance_limit"]
    )
    return dict(
        id=structure_hash(a),
        role="teacher",
        parent=a.info["parent_id"],
        spread_eV_A=spread,
        novelty=distance,
        accepted=eligible,
        energy=float(np.mean([v[0] for v in predicted])),
        forces=forces.mean(0).tolist(),
        weight=w if eligible else 0.0,
    )


def generate(pool, frames, teachers, prior, p):
    candidates = explore(pool, frames, teachers, p["seeds"][0], p["attempts"])
    labels = [label(a, teachers, pool, prior, p) for a in candidates]
    return candidates, labels


def pseudo(atoms, labels, prior):
    out = []
    for a, r in zip(atoms, labels, strict=True):
        if r["accepted"]:
            out.append(dict(r, stress=None, geom=geometry(a, prior)))
    return out
