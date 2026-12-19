"""Create a local end-to-end synthetic study and LAMMPS campaign."""

import argparse
import json
from pathlib import Path

from compact_mlff import api
from portable import make


def calibration_data(root, settings):
    """Generate three independent synthetic calibration sets, one per potential."""
    import numpy as np
    from ase import Atoms
    from ase.io import write
    from ase.calculators.morse import MorsePotential

    files = []
    for k in range(3):
        frames = []
        for i in range(19):
            r = np.random.default_rng(4192 + 19 * k + i).uniform(1.82, 2.18)
            a = Atoms(
                "NaCl",
                positions=[[0, 0, 0], [r, 0, 0]],
                cell=np.eye(3) * 3 * r,
                pbc=True,
            )
            a.info.update(
                role="calibration",
                scope="development",
                method="synthetic-morse-v1",
                group_id=f"stream-{k}-{i}",
                units="ase",
                converged=True,
            )
            a.calc = MorsePotential(**settings)
            a.get_forces()
            frames.append(a)
        files.append(f"calibration-{k}.extxyz")
        write(root / files[-1], frames)
    return dict(files=files, coverage=0.95, limit_meV_A=1000, floor_meV_A=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "lmp", "plugin"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    root = args.output
    make(root, "solid")
    if not api.ingest(root / "recipe.json", root / "data")["ready"]:
        raise ValueError("Synthetic import failed")
    recipe = json.loads((root / "recipe.json").read_text())
    policy = dict(
        study="data/study.yaml",
        lmp=str(args.lmp.resolve()),
        plugin=str(args.plugin.resolve()),
        search=dict(
            epochs=[1, 2],
            seeds=[17, 41],
            repeats=3,
            candidates=3,
            attempts=3,
            md=dict(steps=10, dt_fs=0.1, temperature_K=10),
            objective="memory",
        ),
        start="first",
        radius=0.0001,
        spread_meV_A=10000,
        steps=20,
        segments=2,
        temperature_K=50,
        epochs=4,
        max_labels=2,
        max_cost=4,
        reference=dict(engine="morse", cost=1, settings=recipe["settings"]),
    )
    if args.calibrate:
        policy["calibration"] = calibration_data(root, recipe["settings"])
    (root / "campaign.json").write_text(json.dumps(policy, indent=2) + "\n")


if __name__ == "__main__":
    main()
