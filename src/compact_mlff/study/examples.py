"""Create editable demo and molecular starter files."""

from pathlib import Path

import numpy as np
import yaml
from ase import Atoms
from ase.io import write as export


def initialize(directory, example):
    if example not in ("demo", "molecule"):
        raise ValueError("Expected demo or molecule")
    directory = Path(directory)
    if directory.exists():
        raise ValueError("Choose a new example directory")
    directory.mkdir(parents=True)
    demo = example == "demo"
    cfg = dict(
        scope="SYNTHETIC_TEST_ONLY" if demo else "development",
        systems={},
        seed=431,
        target="reference",
        cutoff=5.0,
        radius=0.15,
        models={f"pair{n}": dict(family="pair", width=n) for n in (6, 12, 24)},
        accuracy=dict(
            energy_meV_atom=3.0, force_meV_A=80.0, worst_meV_A=300.0, method_fraction=0.25
        ),
        budget=dict(calibration=2, rounds=2, batch=2, max_calls=16, stop_when_met=False),
    )
    if demo:
        cfg["sampling"] = dict(
            temperature_K=dict(argon1=100.0, argon2=200.0),
            dt_fs=0.5,
            stride=5,
            frames=4,
            max_displacement_A=0.5,
        )
        cfg["methods"] = {
            k: dict(engine="morse", cost=c, settings=dict(epsilon=e, r0=2.4, rho0=4.0))
            for k, c, e in [("reference", 4, 0.2), ("approximate", 1, 0.1999)]
        }
    else:
        from compact_mlff.project import project_root

        profiles = yaml.safe_load((project_root() / "configs/gpu_engines.yaml").read_text())
        cfg["methods"] = dict(
            reference=dict(
                engine="pyscf",
                cost=32,
                settings=dict(profiles["pyscf"], basis="def2-tzvp", grid_level=5, scf_tol=1e-10),
            ),
            approximate=dict(engine="xtb", cost=1, settings=profiles["xtb"]),
        )
    rng = np.random.default_rng(cfg["seed"])
    for size in (1, 2):
        name = ("argon" if demo else "water") + str(size)
        system = cfg["systems"][name] = dict(weight=1.0)
        for role, n in [("pool", 12), ("valid", 2)]:
            path = directory / f"{name}-{role}.extxyz"
            system[role] = path.name
            frames = []
            for i in range(n):
                if demo:
                    a = Atoms(
                        "Ar" + str(size + 1),
                        positions=[[0, 0, 0], [2.4, 0, 0], [1.2, 2.1, 0]][: size + 1],
                    )
                else:
                    a = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
                    if size == 2:
                        a += a.copy()
                        a.positions[3:] += [2.9, 0, 0]
                a.positions += rng.normal(0, 0.12 if demo else 0.023, (len(a), 3))
                a.info.update(group_id=f"{name}-{role}", role=role)
                frames.append(a)
            export(path, frames, format="extxyz")
    target = directory / "study.yaml"
    target.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return dict(config=str(target), scope=cfg["scope"])
