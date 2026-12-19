"""Deterministic environment maps, coverage ascent and reversible compression."""

import numpy as np
from scipy.spatial import cKDTree

from ..science.grouped import metrics
from ..science.potential import Fits
from ..study.chemistry import geometry_key
from ..study.design import descriptor
from ..study.schema import fields, number
from ..uncertainty.selection import _safe, _water_groups


def options(raw):
    p = dict(clusters=8, steps=3, tolerance=0.0, displacement_A=0.025, net_eV_A=0.01)
    fields(raw, [], p)
    p.update(raw)
    for key in ("clusters", "steps", "displacement_A", "net_eV_A"):
        number(p[key], key, key in ("clusters", "steps"))
    if (
        type(p["tolerance"]) not in (float, int)
        or not 0 <= p["tolerance"] <= 0.1
        or p["displacement_A"] > 0.1
        or p["steps"] > 50
    ):
        raise ValueError("Excessive coverage search or compression tolerance")
    return p


def cluster(train, count):
    points = np.vstack([f.x for f in train])
    # Deterministic farthest-first medoids, followed by a nearest-center assignment.
    centers = [0]
    d = np.linalg.norm(points - points[0], axis=1)
    while len(centers) < count and d.max() > 1e-10:
        j = int(np.argmax(d))
        centers.append(j)
        d = np.minimum(d, np.linalg.norm(points - points[j], axis=1))
    tree = cKDTree(points[centers])
    radius, labels = tree.query(points)
    counts = np.bincount(labels)
    edges = np.cumsum([len(f.atoms) for f in train])
    ids = np.split(labels, edges[:-1])
    novelty = np.array([np.mean(1 / np.sqrt(counts[v])) for v in ids])
    weights = np.clip(novelty / novelty.mean(), 0.25, 4)
    rows = []
    for i, j in enumerate(centers):
        k = int(np.searchsorted(edges, j, side="right"))
        atom = int(j - (edges[k - 1] if k else 0))
        rows.append(
            dict(
                parent=train[k].id,
                atom=atom,
                element=train[k].atoms[atom].symbol,
                population=int(counts[i]),
                radius=float(radius[labels == i].max()),
            )
        )
    return rows, dict(zip([f.id for f in train], weights.tolist())), tree


def inspect(train, arm, fits, p):
    result = {}
    residuals = []
    for group in sorted({f.parent for f in train}):
        others = [f for f in train if f.parent != group]
        batch = [f for f in train if f.parent == group]
        for row in fits.errors(batch, fits.fit(others, arm), arm):
            result[row["id"]] = row
            residuals.append(row["force_meV_A"])
    median = np.median(residuals)
    threshold = median + 6 * max(
        1.0, 1.4826 * np.median(abs(np.array(residuals) - median))
    )
    for f in train:
        r = result[f.id]
        net = float(np.linalg.norm(f.atoms.get_forces().mean(0)))
        r.update(
            net_eV_A=net,
            review=bool(
                net > p["net_eV_A"]
                or r["force_meV_A"] > threshold
                or f.atoms.info.get("converged", True) == False
            ),
        )
    return result


def analyze(train, tune, valid, frames, protocol, raw):
    if (
        any(f.role != "pool" for f in train + tune)
        or len({f.parent for f in train}) < 2
        or {f.parent for f in train} & {f.parent for f in tune + valid}
    ):
        raise ValueError("Require independent development groups")
    p = options(raw)
    cfg = protocol["policy"]
    fits = Fits(train, cfg["cutoff"])
    arm = protocol["arms"]["wide"]
    rows, weights, tree = cluster(train, p["clusters"])
    audit = inspect(train, arm, fits, p)

    def scores(data):
        return metrics(fits.errors(tune, fits.fit(data, arm), arm), cfg["accuracy"])

    base = last = scores(train)
    kept = train.copy()
    for f in sorted(train, key=lambda f: (weights[f.id], f.id)):
        rest = [g for g in kept if g != f]
        if audit[f.id]["review"] or not any(
            g.parent == f.parent and g.system == f.system for g in rest
        ):
            continue
        if any(r["parent"] == f.id for r in rows):
            continue
        trial = scores(rest)
        if all(
            trial["systems"][s][k] <= v * (1 + p["tolerance"]) + 1e-10
            for s, vals in base["systems"].items()
            for k, v in vals.items()
        ):
            kept, last = rest, trial
    reserved = {f.parent for f in tune + valid}
    unused = [
        f
        for f in frames
        if f.role == "pool" and f not in train and f.parent not in reserved
    ]
    known = cKDTree(np.vstack([f.x for f in kept]))
    gaps = []
    for f in unused:
        distances = known.query(f.x)[0]
        gaps.append(
            dict(
                id=f.id,
                atom=int(distances.argmax()),
                distance=float(distances.max()),
                missing=int((distances > cfg["radius"]).sum()),
            )
        )
    return dict(
        clusters=rows,
        weights=weights,
        labels=audit,
        protected=[f.id for f in tune + valid],
        retained=[f.id for f in kept],
        before=base["ratio"],
        after=last["ratio"],
        tolerance=p["tolerance"],
        gaps=sorted(gaps, key=lambda g: -g["distance"]),
        policy=p,
    )


def ascend(train, frames, record, cutoff):
    """A finite-difference ascent step toward sparse descriptor-space regions."""
    p = record["policy"]
    row = min(record["clusters"], key=lambda r: r["population"])
    parent = next(f for f in train if f.id == row["parent"])
    a = parent.atoms.copy()
    groups = _water_groups(a)
    atom = row["atom"]
    species = sorted(set(a.numbers))
    tree = cKDTree(np.vstack([f.x for f in train]))

    def score(b):
        return float(tree.query(descriptor(b, species, cutoff)[atom])[0])

    rng = np.random.default_rng(17)
    log = []
    for step in range(p["steps"]):
        # A one-sided step also supplies a direction at a zero-distance cusp.
        direction = rng.normal(size=3)
        if step:
            direction = np.zeros(3)
            for axis in range(3):
                for sign in (-1, 1):
                    trial = a.copy()
                    trial.positions[atom, axis] += sign * 1e-4
                    direction[axis] += sign * score(trial)
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            break
        best = score(a)
        candidate = None
        for sign in (-1, 1):
            trial = a.copy()
            trial.positions[atom] += sign * p["displacement_A"] * direction / norm
            if not _safe(trial, parent.atoms, groups):
                continue
            value = score(trial)
            if value > best:
                candidate, best = trial, value
        if candidate is None:
            break
        a = candidate
        log.append(best)
    if not log or any(
        abs(geometry_key(a) - geometry_key(f.atoms)).max() < 1e-5 for f in frames
    ):
        return None, []
    a.info = {
        k: a.info[k]
        for k in ("total_charge_e", "spin", "dipole_origin_A")
        if k in a.info
    }
    a.info.update(
        role="proposal",
        operation="coverage_ascent",
        parent_id=parent.id,
        group_id=parent.parent,
    )
    for key in list(a.arrays):
        if key not in ("numbers", "positions", "masses"):
            del a.arrays[key]
    return a, log
