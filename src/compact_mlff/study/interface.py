"""Portable study starters and a local, no-server configuration editor."""

import json
from importlib.resources import files

import yaml

from .examples import initialize
from .schema import read_config


def adaptive(directory):
    initialize(directory, "demo")
    path = directory / "study.yaml"
    cfg = read_config(path)
    cfg.pop("sampling")
    cfg["budget"].update(calibration=3, rounds=3, batch=2, max_calls=24)
    cfg["generation"] = dict(
        adaptive=True,
        blocks={"argon1": [1], "argon2": [1]},
        attempts=64,
        keep=6,
        operations=["translate", "compress", "coordinate", "pack"],
        sizes=[2, 3],
        spacing_A=3.0,
    )
    cfg["fidelity"] = dict(low="approximate", audit_every=3, radius=0.62, width=12)
    cfg["convergence"] = dict(max_cost=200, coverage=0.9, patience=3, min_gain_per_cost=1.0e-6)
    cfg["search"] = dict(objective="bytes", trials=5, md_steps=4, dt_fs=0.1, drift_meV_atom=0.1)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    editor(path, directory / "configure.html")
    return dict(config=str(path), editor=str(directory / "configure.html"), scope=cfg["scope"])


def editor(config, out):
    if out.exists():
        raise ValueError("Use a fresh editor path")
    data = read_config(config)
    if (
        not isinstance(data, dict)
        or not {"methods", "budget", "systems", "accuracy"} <= data.keys()
    ):
        raise ValueError("Supply a full study configuration")
    template = files("compact_mlff.study").joinpath("configure.html").read_text(encoding="utf-8")
    safe = json.dumps(data, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e")
    out.write_text(template.replace("/*POLICY*/", safe), encoding="utf-8")
    return dict(
        editor=str(out),
        instructions="Open locally. Save the downloaded file beside the original YAML.",
    )


def mixture(folder, *, live=False):
    import numpy as np
    from ase.build import molecule
    from ase.io import write

    from .inputs import load_inputs

    folder.mkdir(parents=True)
    water = molecule("H2O")
    ethanol = molecule("CH3CH2OH")
    shift = water.copy()
    shift.translate([4.0, 0.0, 0.0])
    rng = np.random.default_rng(50831)
    systems = {}
    for name, seed in [("water", water), ("ethanol", ethanol), ("mixture", ethanol + shift)]:
        systems[name] = dict(weight=1.0)
        for role, n in [("pool", 3), ("valid", 2)]:
            items = []
            for i in range(n):
                a = seed.copy()
                a.positions += rng.normal(scale=0.018, size=a.positions.shape)
                if name == "mixture":
                    a.positions[-3:] += rng.normal(scale=0.1, size=3)
                a.info = dict(role=role, group_id=f"{name}-{role}")
                items.append(a)
            file = f"{name}-{role}.extxyz"
            systems[name][role] = file
            write(folder / file, items)
    if live:
        from compact_mlff.project import project_root

        recipe = yaml.safe_load((project_root() / "configs/gpu_engines.yaml").read_text())["xtb"]
        target = "gfn2"
        method = dict(engine="xtb", settings=recipe, cost=1)
    else:
        target = "synthetic"
        method = dict(engine="morse", settings=dict(epsilon=0.02, r0=1.2, rho0=3.0), cost=1)
    cfg = dict(
        scope="development" if live else "SYNTHETIC_TEST_ONLY",
        systems=systems,
        chemistry=dict(variable_composition=True),
        seed=50831,
        cutoff=5.0,
        radius=0.08,
        target=target,
        methods={target: method},
        search=dict(
            objective="latency",
            trials=8,
            widths=[16, 32, 64],
            md_steps=3,
            dt_fs=0.1,
            drift_meV_atom=0.5,
        ),
        accuracy=dict(
            energy_meV_atom=10.0, force_meV_A=100.0, worst_meV_A=500.0, method_fraction=0.25
        ),
        generation=dict(
            adaptive=True,
            blocks=dict(water=[3], ethanol=[9], mixture=[9, 3]),
            attempts=64,
            keep=6,
            operations=["bend", "stretch", "torsion", "distort", "coordinate", "rotate"],
        ),
        convergence=dict(coverage=0.95, max_cost=160, patience=2),
        budget=dict(calibration=2, rounds=2, batch=2, max_calls=16, stop_when_met=False),
    )
    path = folder / "study.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    load_inputs(path)
    editor(path, folder / "configure.html")
    return dict(config=str(path), scope=cfg["scope"], editor=str(folder / "configure.html"))
