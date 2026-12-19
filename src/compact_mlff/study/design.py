"""Geometry-only acquisition and a small conservative pair regression baseline."""

from itertools import combinations_with_replacement

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list
from scipy.spatial import cKDTree


def radial(r, cutoff, count):
    """Gaussian distance basis with a differentiable cosine cutoff."""
    grid = np.linspace(0, cutoff, count)
    width = cutoff / (count - 1)
    z = (r[:, None] - grid) / width
    t = np.pi * r[:, None] / cutoff
    exp = np.exp(-0.5 * z * z)
    phi = exp * (1 + np.cos(t)) * 0.5
    return phi, -z / width * phi - exp * np.sin(t) * (0.5 * np.pi / cutoff)


def neighbors(a, cutoff, *, allow_empty=False):
    if not np.isfinite(a.positions).all() or not np.isfinite(a.cell.array).all():
        raise ValueError("Nonfinite geometry")
    if not a.pbc.any() and len(a) <= 128:
        i, j = np.where(~np.eye(len(a), dtype=bool))
        v = a.positions[j] - a.positions[i]
        d = np.linalg.norm(v, axis=1)
        mask = d < cutoff
        i, j, d, v = i[mask], j[mask], d[mask], v[mask]
    else:
        i, j, d, v = neighbor_list("ijdD", a, cutoff)
    if (
        (not len(i) and not allow_empty)
        or (len(i) and d.min() < 0.35)
        or not np.isfinite(d).all()
    ):
        raise ValueError("No interactions or invalid atomic separation")
    return i, j, d, v / d[:, None]


def descriptor(a, species, cutoff):
    """Element-resolved radial moments and directional correlations per atom."""
    i, j, r, u = neighbors(a, cutoff)
    f, _ = radial(r, cutoff, 8)
    blocks = []
    for z in species:
        mask = a.numbers[j] == z
        sums = np.zeros((len(a), 8))
        vectors = np.zeros((len(a), 8, 3))
        np.add.at(sums, i[mask], f[mask])
        np.add.at(vectors, i[mask], f[mask, :, None] * u[mask, None, :])
        blocks.extend([np.log1p(sums), np.log1p(np.linalg.norm(vectors, axis=-1))])
    return np.column_stack([2 * (a.numbers[:, None] == np.array(species)), *blocks])


def basis(a, species, cutoff, count):
    pairs = list(combinations_with_replacement(species, 2))
    i, j, r, u = neighbors(a, cutoff)
    phi, grad = radial(r, cutoff, count)
    energy = np.zeros(1 + len(pairs) * count)
    energy[0] = len(a)
    forces = np.zeros((len(a), 3, len(energy)))
    lo, hi = (
        np.minimum(a.numbers[i], a.numbers[j]),
        np.maximum(a.numbers[i], a.numbers[j]),
    )
    for k, (z1, z2) in enumerate(pairs):
        mask = (lo == z1) & (hi == z2)
        sl = slice(1 + k * count, 1 + (k + 1) * count)
        energy[sl] = 0.5 * phi[mask].sum(axis=0)
        np.add.at(forces[:, :, sl], i[mask], u[mask, :, None] * grad[mask, None, :])
    return energy, forces


def fit(frames, labels, species, cutoff, count):
    # Normalize E and F contributions by atom count so larger boxes do not dominate.
    x, y = [], []
    for frame in frames:
        a = frame.atoms
        e, f = basis(a, species, cutoff, count)
        ref = labels[frame.id]
        norm = np.sqrt(3 * len(a))
        x.extend([e[None, :] / len(a), f.reshape(-1, len(e)) / norm])
        y.extend([[ref["energy"] / len(a)], np.ravel(ref["forces"]) / norm])
    matrix = np.vstack(x)
    reg = np.eye(matrix.shape[1]) * 1e-4
    reg[0, 0] = 0.0
    coef = np.linalg.lstsq(
        np.vstack([matrix, reg]),
        np.r_[np.concatenate(y), np.zeros(len(reg))],
        rcond=None,
    )[0]
    return dict(species=species, cutoff=cutoff, count=count, coefficients=coef.tolist())


class PairCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, spec):
        super().__init__()
        self.spec = spec

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        s = self.spec
        if sorted(set(atoms.numbers)) != s["species"]:
            raise ValueError("Species outside the fitted domain")
        e, f = basis(atoms, s["species"], s["cutoff"], s["count"])
        self.results = dict(
            energy=float(e @ s["coefficients"]), forces=f @ s["coefficients"]
        )


def calibration(pool, n):
    """Start near the system centroid and expand by farthest-point sampling."""
    x = np.array([a.x.mean(axis=0) for a in pool])
    chosen = [int(np.argmin(np.linalg.norm(x - x.mean(axis=0), axis=1)))]
    while len(chosen) < n:
        d = cKDTree(x[chosen]).query(x)[0]
        d[chosen] = -np.inf
        chosen.append(int(d.argmax()))
    return [pool[i] for i in chosen]


def acquire(
    training,
    remaining,
    validation,
    errors,
    costs,
    weights,
    count,
    radius,
    method=None,
    prices=None,
    scorer=None,
):
    """Prioritize systems with gaps, then recompute geometry gain after each pick."""
    if any(f.role != "pool" for f in [*training, *remaining]) or any(
        f.role != "valid" for f in validation
    ):
        raise ValueError("Pool and validation roles crossed")
    known = np.vstack([f.x for f in training])
    info = np.eye(known.shape[1]) + sum(f.x.T @ f.x / len(f.x) for f in training)
    available = list(remaining)
    choices = []
    for _ in range(min(count, len(available))):
        tree = cKDTree(known)
        gaps = {}
        for system in costs:
            probe = np.vstack([f.x for f in validation if f.system == system])
            gaps[system] = float(np.mean(tree.query(probe)[0] > radius))
        pressure = {
            s: weights[s] * (0.1 + gaps[s] + min(errors[s], 5.0)) for s in costs
        }
        candidates = []
        base = np.linalg.slogdet(info)[1]
        for frame in available:
            x = frame.x
            gain = float(np.linalg.slogdet(info + x.T @ x / len(x))[1] - base)
            novelty = float(np.mean(tree.query(x)[0] > radius))
            s = frame.system
            cost = (
                costs[s]
                if method is None
                else method["cost"] * len(frame.atoms) ** method.get("size_exponent", 1)
            )
            if prices is not None:
                cost = prices[frame.id]
            score = pressure[s] * (gain / (1 + gain) + novelty) / cost
            candidates.append(
                dict(
                    id=frame.id,
                    system=s,
                    score=score,
                    logdet_gain=gain,
                    novel_fraction=novelty,
                    validation_gap=gaps[s],
                    error_ratio=errors[s],
                    cost=cost,
                    system_priority=pressure[s],
                )
            )
        if scorer:
            for item in candidates:
                item["default_score"] = item["score"]
                item["score"] = scorer(item["id"], item)
        best = min(candidates, key=lambda r: (-r["score"], r["id"]))
        frame = next(f for f in available if f.id == best["id"])
        available.remove(frame)
        known = np.vstack([known, frame.x])
        info += frame.x.T @ frame.x / len(frame.x)
        choices.append(best)
    return choices
