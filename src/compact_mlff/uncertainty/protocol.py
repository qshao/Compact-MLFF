"""Freeze the input contract and separate replay data from their labels."""

import sys
from dataclasses import replace
from pathlib import Path

import ase
import numpy as np
import scipy

from compact_mlff import plugins
from compact_mlff.data.split import sha256
from compact_mlff.study.control import cost
from compact_mlff.study.inputs import load_inputs
from compact_mlff.study.methods import stored

from .selection import STRATEGIES


def prepare(config, seeds, calibration_groups, audit_slots, attempts, keep):
    if (
        not seeds
        or any(type(n) is not int or n < 0 for n in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Use distinct nonnegative seeds")
    if any(type(n) is not int or n < 0 for n in (calibration_groups, audit_slots, attempts, keep)):
        raise ValueError("Use nonnegative integer counts")
    if attempts and not 0 < keep <= attempts:
        raise ValueError("Require 0 < keep <= attempts")
    cfg, frames, plan = load_inputs(Path(config), check_engines=False)
    if cfg["methods"][cfg["target"]]["engine"] != "stored":
        raise ValueError("Revision replay requires stored development labels")
    if attempts and any(cfg.get("chemistry", {}).get(k, 0) for k in ("charge", "spin")):
        raise ValueError("Targeted generation requires neutral closed-shell systems")
    if set(cfg.get("plugins", {})) - {"acquisition"}:
        raise ValueError("Revision supports only an optional acquisition plugin arm")
    if audit_slots >= cfg["budget"]["batch"]:
        raise ValueError("Reserve fewer audit slots than the batch size")
    if len({tuple(sorted(set(f.atoms.numbers))) for f in frames}) != 1:
        raise ValueError("Use a common element set for the pair baseline")
    root = Path(__file__).resolve().parents[1]
    code = {
        str(p.relative_to(root)): sha256(p)
        for d in ("uncertainty", "study")
        for p in (root / d).glob("*.py")
    }
    code["plugins.py"] = sha256(root / "plugins.py")
    # ASE copies retain metadata and custom arrays. Only expose geometry to selectors.
    geometries = []
    truth = {}
    for f in frames:
        energy, forces = stored(f.atoms, f.id)
        truth[f.id] = dict(energy=float(energy), forces=forces.tolist())
        a = f.atoms.copy()
        for k in list(a.arrays):
            if k not in {"numbers", "positions", "masses", "initial_charges"}:
                del a.arrays[k]
        a.info = {k: v for k, v in a.info.items() if k in {"total_charge_e", "spin", "charge"}}
        geometries.append(replace(f, atoms=a))
    prices = {f.id: cost(cfg, f, cfg["target"]) for f in frames}
    contract = dict(
        version=1,
        inputs=plan,
        policy=cfg,
        seeds=list(seeds),
        strategies=list(STRATEGIES) + (["plugin"] if cfg.get("plugins") else []),
        calibration_groups=calibration_groups,
        audit_slots=audit_slots,
        attempts=attempts,
        keep=keep,
        costs=prices,
        plugins=plugins.identities(cfg),
        code=code,
        versions=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            ase=ase.__version__,
            scipy=scipy.__version__,
        ),
        baseline="pair8",
        challenger="angular_network",
        scope="development",
        live_label_calls=0,
    )
    return contract, geometries, truth


def partition(frames, contract, seed):
    cfg = contract["policy"]
    pool = [f for f in frames if f.role == "pool"]
    valid = [f for f in frames if f.role == "valid"]
    # Keep calibration fixed across seeds. Reserve whole groups, never single atoms.
    groups = sorted({f.parent for f in pool})
    rng = np.random.default_rng(cfg["seed"])
    rng.shuffle(groups)
    held = set(groups[: contract["calibration_groups"]])
    calibration = [f for f in pool if f.parent in held]
    available = [f for f in pool if f.parent not in held]
    rng = np.random.default_rng(seed)
    train = []
    for system in cfg["systems"]:
        choices = [f for f in available if f.system == system]
        rng.shuffle(choices)
        # Prefer distinct parents in the initial draw before sampling siblings.
        first = {f.parent: f for f in choices}
        diverse = list(first.values())
        n = cfg["budget"]["calibration"]
        if len(choices) < n:
            raise ValueError("Insufficient anchors after reserving calibration groups")
        train.extend((diverse + [f for f in choices if f not in diverse])[:n])
    candidates = [f for f in available if f not in train]
    fixed = train + valid + calibration
    debit = sum(contract["costs"][f.id] for f in fixed)
    cap = cfg.get("convergence", {}).get("max_cost", np.inf)
    if (
        not candidates
        or len(fixed) >= cfg["budget"]["max_calls"]
        or debit + min(contract["costs"][f.id] for f in candidates) > cap + 1e-10
    ):
        raise ValueError("No funded acquisition after anchors, calibration and evaluation")
    return train, candidates, calibration, valid
