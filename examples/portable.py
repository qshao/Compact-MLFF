"""Write versioned offline development recipes. Labels are synthetic smoke fixtures."""

import json
from pathlib import Path
import sys
import numpy as np
from ase import Atoms
from ase.io import write
from ase.calculators.morse import MorsePotential


def make(root, system):
    root.mkdir(parents=True)
    periodic = system == "solid"
    if system not in ("solid", "ion"):
        raise ValueError("Choose solid or ion")
    q = 0 if periodic else 1
    sources = []
    for role, values in (
        ("pool", [1.8, 1.95, 2.10, 2.2]),
        ("valid", [1.85, 2.05, 2.15]),
    ):
        frames = []
        for i, r in enumerate(values):
            a = Atoms(
                "NaCl" if periodic else "H2",
                positions=[[0, 0, 0], [r, 0, 0]],
                pbc=periodic,
                cell=np.eye(3) * r * 3 if periodic else None,
            )
            a.info.update(
                group_id=f"{system}-{role}-{i}", role=role, total_charge_e=q, spin=q
            )
            a.calc = MorsePotential(
                epsilon=0.05, r0=2.0, rho0=3.0, rcut1=1.4, rcut2=1.8
            )
            a.get_forces()
            frames.append(a)
        write(root / (role + ".extxyz"), frames)
        sources.append(
            dict(
                path=role + ".extxyz",
                role=role,
                format="extxyz",
                units="ase",
                converged=True,
            )
        )
    recipe = dict(
        version=1,
        scope="development",
        charge=q,
        spin=q,
        method="synthetic-morse-v1",
        settings=dict(epsilon=0.05, r0=2.0, rho0=3.0, rcut1=1.4, rcut2=1.8),
        sources=sources,
        cutoff=3.5,
        accuracy=dict(
            energy_meV_atom=50, force_meV_A=100, worst_meV_A=400, method_fraction=0.25
        ),
    )
    checks = dict(
        force_rmse=dict(limit=0.1),
        energy_rmse=dict(limit=0.05),
        drift=dict(
            limit=0.01, steps=5, temperature_K=10, ensemble="NVE", dt_fs=0.1, seed=7
        ),
    )
    checks["strain" if periodic else "dimer"] = dict(limit=0.05)
    for name, value in (
        ("recipe", recipe),
        ("policy", dict(radius=0.6, checks=checks)),
    ):
        (root / (name + ".json")).write_text(json.dumps(value, indent=2))


if __name__ == "__main__":
    make(Path(sys.argv[1]), sys.argv[2])
