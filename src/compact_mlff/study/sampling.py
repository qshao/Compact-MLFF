"""Choose and propagate a training parent using the current fitted potential."""

import numpy as np
from ase import units
from ase.md.verlet import VelocityVerlet
from scipy.spatial import cKDTree

from compact_mlff.physics.cache import structure_hash

from . import models
from .chemistry import domain, geometry_key
from .design import descriptor
from .inputs import Frame
from .storage import local_payload, read, write


def propose(folder, cfg, training, remaining, validation, best, costs, weights):
    settings = cfg["sampling"]
    tree = cKDTree(np.vstack([f.x for f in training]))
    scores = {}
    for s in costs:
        probe = np.vstack([f.x for f in validation if f.system == s])
        gap = float(np.mean(tree.query(probe)[0] > cfg["radius"]))
        error = best["systems"][s]["ratio"]
        scores[s] = weights[s] * (0.1 + gap + min(error, 5.0)) / costs[s]
    system = min(scores, key=lambda s: (-scores[s], s))
    parents = [f for f in training if f.system == system]
    iteration = best["iteration"]
    parent = parents[iteration % len(parents)]
    seed = cfg["seed"] + iteration
    binding = dict(
        scores=scores,
        system=system,
        parent=parent.id,
        seed=seed,
        model=best["sha256"],
        iteration=iteration,
    )
    path = folder / "sampling.json"
    a = parent.atoms.copy()
    if not path.exists():
        trial = folder / best["name"]
        meta = read(trial / "model.json")
        a.calc = models.calculator(local_payload(trial, meta["file"]), meta)
        masses = a.get_masses()[:, None]
        p = np.random.default_rng(seed).normal(size=(len(a), 3))
        p *= np.sqrt(masses * units.kB * settings["temperature_K"][system])
        a.set_momenta(p - masses * p.sum(axis=0) / masses.sum())
        integrator = VelocityVerlet(a, timestep=settings["dt_fs"] * units.fs)
        positions = []
        for step in range(settings["stride"] * settings["frames"]):
            integrator.run(1)
            if (
                not np.isfinite(a.positions).all()
                or np.linalg.norm(a.positions - parent.atoms.positions, axis=1).max()
                > settings["max_displacement_A"]
            ):
                raise ValueError(
                    "MD exceeded displacement guard. Review model and sampling settings."
                )
            if (step + 1) % settings["stride"] == 0:
                positions.append(a.positions.tolist())
        write(path, dict(binding=binding, positions=positions))
    record = read(path)
    if record["binding"] != binding or len(record["positions"]) != settings["frames"]:
        raise ValueError("MD provenance changed")
    keys = [
        geometry_key(f.atoms)
        for f in training + remaining + validation
        if sorted(f.atoms.numbers) == sorted(a.numbers)
    ]
    frames = []
    for i, positions in enumerate(record["positions"]):
        a = parent.atoms.copy()
        a.positions = positions
        domain(a)
        key = geometry_key(a)
        if any(np.max(abs(key - other)) <= 1e-5 for other in keys):
            continue
        keys.append(key)
        from .chemistry import vocabulary

        x = descriptor(a, vocabulary(training), cfg["cutoff"])
        frames.append(
            Frame(
                f"{system}-md-{iteration}-{i}",
                system,
                "pool",
                parent.parent,
                a,
                x,
                structure_hash(a),
            )
        )
    return frames, dict(binding, generated=len(frames))
