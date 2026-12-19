"""Study-wide element vocabulary and explicit electronic-state contracts."""

import numpy as np
from ase.geometry import find_mic

from .schema import fields


def electronic_state(a, state):
    fields(state, ["charge", "spin"])
    q, s = state["charge"], state["spin"]
    if type(q) != int or type(s) != int or s < 0:
        raise ValueError("Expected integer charge and nonnegative spin (2S)")
    electrons = int(a.numbers.sum()) - q
    if electrons <= 0 or electrons < s or (electrons - s) % 2:
        raise ValueError("Invalid electron count for charge and spin")
    if (
        a.info.get("charge", q) != q
        or a.info.get("total_charge_e", 0) != q
        or a.info.get("spin", 0) != s
        or (
            a.has("initial_charges")
            and not np.isclose(a.get_initial_charges().sum(), q)
        )
    ):
        raise ValueError("Frame state differs from declared total_charge_e and spin")
    if a.pbc.any() and (q or s):
        raise ValueError("Non-neutral or open-shell states require isolated geometries")


def compatible(a, identity):

    if "formulas" not in identity:
        return domain(a) == identity
    row = domain(a, identity["state"])
    return (
        row["periodic"] == identity["periodic"]
        and row["formula"] in identity["formulas"]
        and (
            not identity.get("compositions")
            or a.get_chemical_formula() in identity["compositions"]
        )
    )


def vocabulary(frames):
    return sorted({int(z) for f in frames for z in f.atoms.numbers})


def compositions(frames, species):
    return np.array(
        [[np.count_nonzero(f.atoms.numbers == z) for z in species] for f in frames],
        float,
    )


def domain(a, state=None):
    if (
        len(a) < 2
        or not np.isfinite(a.positions).all()
        or not np.isfinite(a.cell.array).all()
        or not np.isfinite(a.get_initial_charges()).all()
        or a.constraints
        or a.numbers.min() < 1
        or a.get_initial_magnetic_moments().any()
        or (
            state is None
            and (
                a.info.get("total_charge_e", 0) != 0
                or a.info.get("charge", 0) != 0
                or a.info.get("spin", 0) != 0
                or abs(a.get_initial_charges().sum()) > 1e-8
                or a.numbers.sum() % 2
            )
        )
    ):
        raise ValueError(
            "Expected finite neutral singlet geometries without constraints"
        )
    if state is not None:
        electronic_state(a, state)
    if a.pbc.any() and (not a.pbc.all() or np.linalg.det(a.cell.array) <= 0):
        raise ValueError("Only isolated or fully periodic systems supported")
    return dict(
        periodic=bool(a.pbc.all()),
        formula=a.get_chemical_formula(mode="hill", empirical=True),
    )


def geometry_key(a):
    i, j = np.triu_indices(len(a), 1)
    v = a.positions[i] - a.positions[j]
    if a.pbc.all():
        v = find_mic(v, a.cell, a.pbc)[0]
    d = np.linalg.norm(v, axis=1)
    if d.min() < 0.35:
        raise ValueError("Severe atomic overlap")
    lo = np.minimum(a.numbers[i], a.numbers[j])
    hi = np.maximum(a.numbers[i], a.numbers[j])
    return d[np.lexsort((d, hi, lo))]
