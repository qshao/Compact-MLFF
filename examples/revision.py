"""Prepare classical development and independent confirmation inputs for uncertainty replay."""

import argparse
from pathlib import Path

import ase
import numpy as np
import yaml
from ase.io import write
from materials import copper, dimer


def prepare(folder, system):
    build, level = {"water": (dimer, "TIP3P"), "copper": (copper, "EMT")}[system]
    method = f"ASE-{ase.__version__}-{level}"
    folder.mkdir(parents=True, exist_ok=False)
    # Each child stream produces a single uncorrelated geometry, never adjacent MD frames.
    for role, count, seed in [("pool", 40, 1801), ("valid", 6, 1802), ("confirmation", 6, 1803)]:
        frames = []
        for index, child in enumerate(np.random.SeedSequence(seed).spawn(count)):
            atoms = build(np.random.default_rng(child))
            atoms.info.update(
                role=role, group_id=f"{system}-{seed}-{index}", system=system, method=method
            )
            atoms.get_potential_energy()
            atoms.get_forces()
            frames.append(atoms)
        write(folder / f"{role}.extxyz", frames)
    # Reserve 19 pool groups for split calibration in the replay command.
    # Each arm consumes at most 19 + 6 validation + 6 anchors + 2 batches of 4.
    cfg = dict(
        scope="development",
        seed=431,
        cutoff=3.5 if system == "copper" else 5.0,
        radius=0.15,
        systems={system: dict(pool="pool.extxyz", valid="valid.extxyz", weight=1.0)},
        methods=dict(reference=dict(engine="stored", id=method, cost=1)),
        target="reference",
        models=dict(pair8=dict(family="pair", width=8)),
        accuracy=dict(energy_meV_atom=5, force_meV_A=100, worst_meV_A=500, method_fraction=0.25),
        budget=dict(calibration=6, rounds=2, batch=4, max_calls=39, stop_when_met=False),
    )
    path = folder / "study.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--example", choices=["water", "copper"], default="water")
    args = parser.parse_args()
    print(prepare(args.directory, args.example))


if __name__ == "__main__":
    main()
