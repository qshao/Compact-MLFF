"""Load grouped development structures and plan label costs."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import iread

from compact_mlff.data.split import sha256
from compact_mlff.physics.cache import structure_hash

from .chemistry import domain, geometry_key
from .design import descriptor
from .examples import initialize as initialize
from .schema import fields as fields
from .schema import gpu_needed, read_config, validate
from .schema import name_ok as name_ok
from .schema import number as number


@dataclass(eq=False)
class Frame:
    id: str
    system: str
    role: str
    parent: str
    atoms: Atoms
    x: np.ndarray
    digest: str


def development_path(path):
    path = path.resolve()
    if (
        any(
            re.search(
                r"(^|[._-])(holdout|reserved|confirmation|final|test)([._-]|$)",
                p.lower(),
            )
            for p in path.parts[-2:]
        )
        or any(
            p.lower()
            in {"holdout", "reserved", "confirmation", "final", "test", "water_v1"}
            for p in path.parts[:-2]
        )
        or "water_v1" in path.parts
    ):
        raise ValueError(f"Use explicit development data only: {path}")
    return path


def load_inputs(config, *, check_engines=True):
    config = Path(config).resolve()
    cfg = read_config(config)
    from .search import expand

    if not isinstance(cfg, dict):
        raise ValueError("Expected study configuration mapping")
    expand(cfg)
    validate(cfg)
    from .control import validate_policy

    validate_policy(cfg)
    from compact_mlff import plugins

    plugins.validate(cfg, check_installed=check_engines)
    chem = cfg.get("chemistry", {})
    state = {k: chem.get(k, 0) for k in ("charge", "spin")}
    formulas = set()
    hashes = {"config": sha256(config)}
    frames, roles, seen = [], {}, {}
    identity = None
    stored = cfg["methods"][cfg["target"]]["engine"] == "stored"
    for name, system in cfg["systems"].items():
        for role in ("pool", "valid"):
            path = development_path(config.parent / system[role])
            hashes[f"{name}/{role}"] = sha256(path)
            count = 0
            for a in iread(path, format="extxyz"):
                if (
                    a.info.get("role") != role
                    or any(a.info.get(k, role) != role for k in ("split", "subset"))
                    or a.info.get("scope", cfg["scope"]) != cfg["scope"]
                ):
                    raise ValueError(f"Expected role={role} on every frame in {path}")
                parent = a.info.get("group_id")
                if (
                    not isinstance(parent, str)
                    or not parent.strip()
                    or roles.setdefault(parent, role) != role
                ):
                    raise ValueError(
                        "Missing or shared group_id between pool and validation"
                    )
                if (
                    stored
                    and a.info.get("method") != cfg["methods"][cfg["target"]]["id"]
                ):
                    raise ValueError("Stored method ID mismatch")
                d = domain(a, state if chem else None)
                formulas.add(d["formula"])
                if identity is None:
                    identity = d
                if d["periodic"] != identity["periodic"] or (
                    d != identity and not chem.get("variable_composition")
                ):
                    raise ValueError(
                        "Separate studies required for different stoichiometries or boundaries"
                    )
                key = geometry_key(a)
                others = seen.setdefault(tuple(sorted(a.numbers)), [])
                if any(np.max(abs(key - other)) <= 1e-5 for other in others):
                    raise ValueError(f"Duplicate geometry in {path}")
                others.append(key)
                if stored:
                    from .methods import stored as read_label

                    _, forces = read_label(a, str(path))
                    if "forces" not in a.calc.results:
                        # Normalize the singular legacy force array for ASE consumers.
                        a.calc.results["forces"] = forces.copy()
                else:
                    a.calc = None
                    for k in ("force", "forces"):
                        a.arrays.pop(k, None)
                x = descriptor(a, sorted(set(a.numbers)), cfg["cutoff"])
                frames.append(
                    Frame(
                        f"{name}-{role}-{count}",
                        name,
                        role,
                        parent,
                        a,
                        x,
                        structure_hash(a),
                    )
                )
                count += 1
            if count < (1 if role == "valid" else cfg["budget"]["calibration"]):
                raise ValueError(f"Insufficient {role} frames in {path}")
    if chem:
        from .chemistry import vocabulary

        species = vocabulary(frames)
        for frame in frames:
            frame.x = descriptor(frame.atoms, species, cfg["cutoff"])
        identity = dict(
            periodic=identity["periodic"],
            formulas=sorted(formulas),
            species=species,
            state=state,
            compositions=sorted({f.atoms.get_chemical_formula() for f in frames})
            if chem.get("variable_composition") or any(state.values())
            else [],
        )
    if "generation" in cfg:
        from .generation import policy, seed_data

        if stored:
            raise ValueError(
                "New geometry proposals require live labels. Use study generate for offline screening"
            )
        p = policy(cfg)
        for f in frames:
            if f.role == "pool":
                seed_data(f, p)
    if identity["periodic"] and any(
        m["engine"] in ("pyscf", "xtb") for m in cfg["methods"].values()
    ):
        raise ValueError("Use QE for periodic DFT")
    if not identity["periodic"] and any(
        m["engine"] == "qe" for m in cfg["methods"].values()
    ):
        raise ValueError("QE requires periodic cells")
    if any(m["family"] not in ("pair", "network") for m in cfg["models"].values()):
        if not identity["periodic"] or formulas != {"H2O"} or cfg["cutoff"] < 4:
            raise ValueError("Native backends require periodic water and cutoff >=4 Å")
        for f in frames:
            if min(f.atoms.cell.lengths()) <= 2 * cfg["cutoff"]:
                raise ValueError("Use periodic cells larger than twice the cutoff")
    for method in cfg["methods"].values():
        if check_engines and method["engine"] in ("qe", "pyscf", "xtb"):
            from .methods import reference_engine

            calc = reference_engine(method, config.parent, 0)
            calc.fingerprint()
            for frame in frames:
                calc.validate(frame.atoms)
    b = cfg["budget"]
    n = b["calibration"] * len(cfg["systems"])
    valid = sum(f.role == "valid" for f in frames)
    needed = n * len(cfg["methods"]) + valid
    if needed > b["max_calls"]:
        raise ValueError(f"Initial comparisons and validation require {needed} calls")
    from .control import initial

    _, initial_cost = initial(cfg, frames)
    return (
        cfg,
        frames,
        dict(
            domain=identity,
            files=hashes,
            initial_calls=needed,
            initial_cost=initial_cost,
            pool=len(frames) - valid,
            validation=valid,
            gpu=gpu_needed(cfg),
            scope=cfg["scope"],
        ),
    )
