"""Species-resolved liquid diagnostics for a fixed periodic cell."""

from itertools import combinations_with_replacement

import numpy as np
from ase.geometry import find_mic


def liquid_profile(frames, *, cutoff, dt_fs, bins=60, rmax=None):
    """Partial RDFs, coordination populations and single-origin MSD, without inferring diffusion."""
    if (
        len(frames) < 2
        or not np.isfinite([cutoff, dt_fs]).all()
        or min(dt_fs, cutoff) <= 0
    ):
        raise ValueError("Need two snapshots and positive sampling parameters")
    start = frames[0]
    if not len(start) or not start.pbc.all() or start.cell.rank != 3:
        raise ValueError("Need periodic cell")
    limit = 0.5 / np.linalg.norm(np.linalg.inv(start.cell.array), axis=0).max()
    stop = limit if rmax is None else rmax
    if (
        not 0 < cutoff <= stop <= limit + 1e-10
        or not isinstance(bins, (int, np.integer))
        or bins < 1
    ):
        raise ValueError("Invalid RDF or coordination radius")
    if any(
        not a.pbc.all()
        or not np.array_equal(a.numbers, start.numbers)
        or not np.allclose(a.cell, start.cell, atol=1e-8, rtol=0)
        or not np.isfinite(a.positions).all()
        for a in frames
    ):
        raise ValueError("Need finite positions, same cell and atom order")
    species = np.array(start.get_chemical_symbols())
    kinds = np.unique(species)
    edges = np.linspace(0, stop, bins + 1)
    shell = 4 * np.pi / 3 * np.diff(edges**3) / start.get_volume()
    g, coordination = _structure(frames, species, kinds, cutoff, edges, shell)
    msd = _displacement(frames, species, kinds)
    return {
        "r_A": ((edges[1:] + edges[:-1]) * 0.5).tolist(),
        "rdf": g,
        "coordination": coordination,
        "cutoff_A": cutoff,
        "msd_A2": msd,
        "dt_fs": dt_fs,
        "frames": len(frames),
    }


def _structure(frames, species, kinds, cutoff, edges, shell):
    """Accumulate unique pairs in bounded chunks, even for large supercells."""
    rdf, coordination = {}, {}
    indices = {k: np.flatnonzero(species == k) for k in kinds}
    for a, b in combinations_with_replacement(kinds, 2):
        left, right = indices[a], indices[b]
        pairs = len(left) * len(right) if a != b else len(left) * (len(left) - 1) // 2
        if not pairs:
            continue
        hist = np.zeros(len(shell), dtype=np.int64)
        populations = {(a, b): np.zeros(len(right) + 1, dtype=np.int64)}
        if a != b:
            populations[b, a] = np.zeros(len(left) + 1, dtype=np.int64)
        for frame in frames:
            counts = np.zeros(len(frame), dtype=np.int64)
            for start in range(0, len(left) * len(right), 65536):
                ids = np.arange(start, min(start + 65536, len(left) * len(right)))
                i, j = left[ids // len(right)], right[ids % len(right)]
                if a == b:
                    mask = i < j
                    i, j = i[mask], j[mask]
                if not len(i):
                    continue
                _, d = find_mic(
                    frame.positions[i] - frame.positions[j], frame.cell, True
                )
                hist += np.histogram(d[d < edges[-1]], edges)[0]
                close = d < cutoff
                counts += np.bincount(i[close], minlength=len(frame))
                counts += np.bincount(j[close], minlength=len(frame))
            for (center, _), values in populations.items():
                values += np.bincount(counts[indices[center]], minlength=len(values))
        rdf[f"{a}-{b}"] = (hist / (len(frames) * pairs * shell)).tolist()
        for (center, neighbor), values in populations.items():
            coordination[f"{center}-{neighbor}"] = (
                np.trim_zeros(values, "b") / values.sum()
            ).tolist()
    return rdf, coordination


def _displacement(frames, species, kinds):
    """Unwrap consecutive minimum-image increments and remove mass-weighted drift."""
    masses = frames[0].get_masses()
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Need positive finite atomic masses")
    displacement = np.zeros_like(frames[0].positions)
    result = {str(k): [0.0] for k in kinds}
    for prev, frame in zip(frames, frames[1:]):
        steps, _ = find_mic(frame.positions - prev.positions, frame.cell, True)
        displacement += steps - np.average(steps, axis=0, weights=masses)
        squared = np.sum(displacement**2, axis=1)
        for k in kinds:
            result[str(k)].append(float(squared[species == k].mean()))
    return result


def mechanical_errors(predicted, reference):
    """Tensile-positive ASE Voigt order. Outputs use input stress units."""
    p, r = (np.asarray(a, float) for a in (predicted, reference))
    if (
        p.shape != r.shape
        or p.ndim != 2
        or p.shape[1] != 6
        or not p.size
        or not np.isfinite([p, r]).all()
    ):
        raise ValueError("Expected matching finite (frames, 6) stress arrays")
    d = p - r
    dp = -d[:, :3].mean(1)
    return {
        "voigt_rmse": float(np.mean(d * d) ** 0.5),
        "pressure_rmse": float(np.mean(dp * dp) ** 0.5),
        "pressure_bias": float(dp.mean()),
    }


def check_limits(metrics, limits):
    """Apply declared upper limits independently. Missing evidence cannot pass."""
    if not limits or any(not np.isfinite(x) or x < 0 for x in limits.values()):
        raise ValueError("Need finite nonnegative limits")
    result = {}
    for key, bound in limits.items():
        x = metrics.get(key)
        result[key] = (
            "missing"
            if x is None
            else ("pass" if np.isfinite(x) and 0 <= x <= bound else "fail")
        )
    return result
