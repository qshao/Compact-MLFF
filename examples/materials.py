"""Create small classical reference sets, then fit and replay a stored-label study."""

import argparse
from pathlib import Path

import ase
import numpy as np
import yaml
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.tip3p import TIP3P, angleHOH, rOH
from ase.io import write
from scipy.spatial.transform import Rotation

from compact_mlff import api


def dimer(rng):
    """Rotate two rigid TIP3P molecules around their oxygen centers."""
    angle = np.deg2rad(angleHOH)
    water = rOH * np.array([[0, 0, 0], [1, 0, 0], [np.cos(angle), np.sin(angle), 0]])
    left, right = (r.apply(water) for r in Rotation.random(2, random_state=rng))
    right[:, 0] += rng.uniform(2.85, 3.65)
    atoms = Atoms("OH2OH2", positions=np.vstack((left, right)))
    atoms.calc = TIP3P()
    return atoms


def copper(rng):
    """Perturb a periodic 32-atom FCC supercell under isotropic strain."""
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    atoms.set_cell(atoms.cell * rng.uniform(0.98, 1.02), scale_atoms=True)
    atoms.positions += rng.normal(0, 0.035, atoms.positions.shape)
    atoms.calc = EMT()
    return atoms


def prepare(folder, system):
    build, level = {"water": (dimer, "TIP3P"), "copper": (copper, "EMT")}[system]
    method = f"ASE-{ase.__version__}-{level}"
    folder.mkdir(parents=True)
    for role, count, seed in [("pool", 12, 157), ("valid", 4, 983)]:
        rng = np.random.default_rng(seed)
        frames = []
        for _ in range(count):
            atoms = build(rng)
            atoms.info.update(role=role, group_id=f"{system}-{seed}", method=method)
            atoms.get_potential_energy()
            atoms.get_forces()
            frames.append(atoms)
        write(folder / f"{role}.extxyz", frames)
    cfg = dict(
        scope="development",
        seed=431,
        cutoff=3.5 if system == "copper" else 5.0,
        radius=0.15,
        systems={system: dict(pool="pool.extxyz", valid="valid.extxyz", weight=1.0)},
        methods=dict(reference=dict(engine="stored", id=method, cost=1)),
        target="reference",
        models={f"pair{w}": dict(family="pair", width=w) for w in (6, 12)},
        accuracy=dict(energy_meV_atom=5, force_meV_A=100, worst_meV_A=500, method_fraction=0.25),
        budget=dict(calibration=4, rounds=2, batch=2, max_calls=12, stop_when_met=False),
    )
    path = folder / "study.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=["water", "copper"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True)
    config = prepare(root / "inputs", args.system)
    print(api.load_inputs(config)[2])
    print(api.run(config, root / "fit"))
    assert api.audit(root / "fit")["verified"]
    print(api.benchmark(config, root / "replay", [17, 41, 73]))


if __name__ == "__main__":
    main()
