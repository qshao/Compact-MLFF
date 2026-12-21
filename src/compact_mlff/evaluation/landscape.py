"""Finite displacement tests for paired periodic or molecular configurations."""

import numpy as np
from ase.geometry import find_mic

from compact_mlff.physics.paired import pair_geometry


def displacements(frames):
    if not frames or len(frames) % 2:
        raise ValueError("Incomplete pair")
    result = []
    for a, b in zip(frames[::2], frames[1::2], strict=True):
        if (
            not np.array_equal(a.numbers, b.numbers)
            or not np.array_equal(a.pbc, b.pbc)
            or not np.allclose(a.cell, b.cell, atol=1e-9, rtol=0)
            or a.info.get("group_id") != b.info.get("group_id")
        ):
            raise ValueError("Mismatched pair")
        result.append(find_mic(b.positions - a.positions, a.cell, a.pbc)[0])
    return np.stack(result)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def landscape(force_error, dx, sites=None):
    """Errors are predicted minus reference, in eV/Å, alternating parent and partner."""
    length, u = pair_geometry(dx)
    err = np.asarray(force_error, dtype=float)
    if err.shape != (2 * len(u), *u.shape[1:]) or not np.isfinite(err).all():
        raise ValueError("Invalid force errors")
    v = np.linalg.norm(err, axis=-1)
    delta = err[1::2] - err[::2]
    k = -np.einsum("pij,pij->p", delta, u) / length
    result = {
        "rmse": rms(err),
        "max": float(v.max()),
        "stiffness_rmse": rms(k),
        "stiffness_errors": k.tolist(),
        "delta_vector_rmse": rms(np.linalg.norm(delta, axis=-1)),
    }
    for q in [75, 95, 99]:
        result[f"p{q}"] = float(np.percentile(v, q))
    if sites is not None:
        s = np.asarray(sites)
        if (
            s.shape != (len(u),)
            or s.dtype.kind not in "iu"
            or (s < 0).any()
            or (s >= u.shape[1]).any()
        ):
            raise ValueError("Invalid response sites")
        result["response"] = rms(np.linalg.norm(delta[np.arange(len(u)), s], axis=1))
    return result
