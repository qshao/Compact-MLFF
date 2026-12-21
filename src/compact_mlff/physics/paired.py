"""Add matched force differences and directional stiffness to energy/force ridge fits."""

import numpy as np

from .contact_fit import contact_fit


def pair_geometry(displacements):
    dx = np.asarray(displacements, dtype=float)
    if dx.ndim != 3 or dx.shape[-1] != 3 or not dx.size or not np.isfinite(dx).all():
        raise ValueError("Expected finite paired displacements (pairs, atoms, 3)")
    length = np.linalg.norm(dx.reshape(len(dx), -1), axis=1)
    if np.any(length < 1e-8):
        raise ValueError("Degenerate displacement")
    return length, dx / length[:, None, None]


def paired_fit(
    X,
    y,
    penalty,
    rows,
    fixed,
    *,
    sites,
    displacements,
    groups,
    response=0.0,
    stiffness=0.0,
    stress=None,
):
    """Adjacent parent/perturbed training frames. Return weights and total-energy bias.

    Targets must already subtract fixed physical contributions. Response weights the
    three central force differences. Stiffness weights the squared directional
    secant error (coefficient in Å²). Use the same normalized ridge convention.
    Optional stress is (Voigt design, residual target, weight) with six rows
    per frame in ASE order. Use matching eV/Å³ units and a weight in Å⁴.
    """
    length, u = pair_geometry(displacements)
    pairs, atoms, _ = u.shape
    sites = np.asarray(sites)
    groups = np.asarray(groups)
    nf = 3 * atoms
    if (
        X.ndim != 3
        or X.shape[:2] != (2 * pairs, 1 + nf)
        or y.shape != X.shape[:2]
        or sites.shape != (pairs,)
        or sites.dtype.kind not in "iu"
        or (sites < 0).any()
        or (sites >= atoms).any()
        or groups.shape != (2 * pairs,)
        or not np.array_equal(groups[::2], groups[1::2])
        or not np.isfinite([response, stiffness]).all()
        or min(response, stiffness) < 0
    ):
        raise ValueError("Invalid pair, group, or loss weight")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite regression inputs")
    if stress is not None:
        design, values, weight = stress
        design, values = np.asarray(design, float), np.asarray(values, float)
        if (
            design.shape != (len(X), 6, X.shape[-1])
            or values.shape != (len(X), 6)
            or not np.isfinite(design).all()
            or not np.isfinite(values).all()
            or not np.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError("Invalid stress rows")
    if response == stiffness == 0 and stress is None:
        return contact_fit(X, y, penalty, rows, fixed)
    scale = np.sqrt((nf + (3 if stress is None else 9)) / nf)

    def augment(a, stress_rows):
        diff = (a[1::2, 1:] - a[::2, 1:]).reshape(pairs, atoms, 3, -1)
        extra = np.zeros((pairs, 6, a.shape[-1]))
        extra[:, :3] = np.sqrt(response) * diff[np.arange(pairs), sites]
        extra[:, 3] = (
            -np.sqrt(stiffness) * np.einsum("pij,pijk->pk", u, diff) / length[:, None]
        )
        pieces = [a, extra.reshape(2 * pairs, 3, -1)]
        if stress_rows is not None:
            pieces.append(np.sqrt(weight) * stress_rows)
        result = np.concatenate(pieces, axis=1)
        # contact_fit scales energies by 144 / number of force rows.
        result[:, 0] *= scale
        return result

    w, b = contact_fit(
        augment(X, None if stress is None else design),
        augment(y[:, :, None], None if stress is None else values[:, :, None])[:, :, 0],
        penalty,
        rows,
        fixed,
    )
    return w, b / scale
