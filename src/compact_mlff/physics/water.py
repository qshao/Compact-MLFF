"""Explicit water topology using unique minimum-image O-H assignments."""

import numpy as np
from ase.geometry import find_mic


def validate_water(atoms):
    if (
        any(atoms.info.get(k, 0) != 0 for k in ("charge", "total_charge_e", "spin"))
        or atoms.get_initial_magnetic_moments().any()
        or not np.isclose(atoms.get_initial_charges().sum(), 0.0, atol=1e-10)
    ):
        raise ValueError("Charged or open-shell systems are outside the neutral-water study")
    if not atoms.pbc.all() or np.linalg.det(atoms.cell.array) <= 0:
        raise ValueError("Right-handed fully periodic cell required")
    if set(atoms.numbers) != {1, 8} or sum(atoms.numbers == 1) != 2 * sum(
        atoms.numbers == 8
    ):
        raise ValueError("Only neutral stoichiometric H/O water supported")
    if (
        not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
    ):
        raise ValueError("Nonfinite water geometry")


def infer_molecules(atoms):
    validate_water(atoms)
    oxygens = np.flatnonzero(atoms.numbers == 8)
    hydrogens = np.flatnonzero(atoms.numbers == 1)
    distances = atoms.get_all_distances(mic=True)[np.ix_(hydrogens, oxygens)]
    nearest = np.argmin(distances, axis=1)
    ordered = np.sort(distances, axis=1)
    if len(oxygens) > 1 and np.any(ordered[:, 1] - ordered[:, 0] < 0.15):
        raise ValueError(
            "Ambiguous/proton-sharing topology is outside fixed-water scope"
        )
    molecules = []
    for index, oxygen in enumerate(oxygens):
        bonded = hydrogens[nearest == index]
        if len(bonded) != 2:
            raise ValueError(
                "Every oxygen must have exactly two uniquely assigned hydrogens"
            )
        molecules.append((int(oxygen), *map(int, bonded)))
    validate_molecules(atoms, molecules)
    return tuple(molecules)


def validate_molecules(atoms, molecules):
    validate_water(atoms)
    flat = [i for group in molecules for i in group]
    if len(flat) != len(atoms) or sorted(flat) != list(range(len(atoms))):
        raise ValueError("Molecule mapping must cover each atom exactly once")
    bonds = []
    for oxygen, h1, h2 in molecules:
        if tuple(atoms.numbers[[oxygen, h1, h2]]) != (8, 1, 1):
            raise ValueError("Molecular topology/element ordering mismatch")
        bonds.extend(
            [
                atoms.positions[h1] - atoms.positions[oxygen],
                atoms.positions[h2] - atoms.positions[oxygen],
            ]
        )
    _, lengths = find_mic(np.asarray(bonds), atoms.cell, pbc=True)
    if np.any(lengths < 0.5) or np.any(lengths > 1.6):
        raise ValueError(
            "Fixed-water O-H validity envelope [0.5,1.6] Angstrom exceeded"
        )


def whole_positions(atoms, molecules):
    """Put each hydrogen in its oxygen's image for nonperiodic PME exceptions."""
    positions = atoms.positions.copy()
    indices = np.asarray(molecules, dtype=int)
    oxygen = np.repeat(indices[:, 0], 2)
    hydrogen = indices[:, 1:].reshape(-1)
    bonds, _ = find_mic(positions[hydrogen] - positions[oxygen], atoms.cell, pbc=True)
    positions[hydrogen] = positions[oxygen] + bonds
    return positions
