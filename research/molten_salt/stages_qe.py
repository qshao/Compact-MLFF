"""Convergence studies for salts beyond NaCl, isolated from the MS1 budget."""

import math
import sys

import numpy as np
import yaml

from audit_qe import audit
from liquid import INPUT, material_paths, screen, trajectory
from pilot import accurate, difference
from reference import point
from salt_common import OUT, ROOT, lease, read, sha256, write
from salts import MATERIALS

STUDY = OUT.parent / "reference-001"
INDEX = {m.name: i for i, m in enumerate(MATERIALS)}


def bounds(name):
    table = read(INPUT / "preflight.json")["systems"]
    # One recipe across compositions, including both endpoint controls.
    names = (
        [n for n in INDEX if n.startswith("licl-")]
        if name.startswith("licl-")
        else [name]
    )
    e, r = np.max([table[n]["paw_lower_bounds"] for n in names], axis=0)
    return (max(int(e), 60), max(int(r), 480), 1)


def settings(a, spec):
    cfg = yaml.safe_load((ROOT / "configs/gpu_engines.yaml").read_text())["qe"]
    cfg["executable"] = str(ROOT / cfg["executable"])
    table = read(INPUT / "preflight.json")["pseudopotentials"]
    files = {}
    for s in set(a.get_chemical_symbols()):
        p = table[s]
        if p["wfc"] > spec[0] or p["rho"] > spec[1]:
            raise ValueError("Cutoffs below PAW recommendations")
        dirs = (
            ROOT / "runs/p7/gpu_engines_001/pseudo",
            OUT / "pseudo",
            OUT.parent / "pslibrary",
        )
        path = next(d / p["name"] for d in dirs if (d / p["name"]).exists())
        if sha256(path) != p["sha256"]:
            raise ValueError(path)
        files[s] = str(path)
    cfg.update(
        pseudopotentials=files,
        ecutwfc=spec[0],
        ecutrho=spec[1],
        kpts=[spec[2]] * 3,
        gamma_only=spec[2] == 1,
        conv_thr=1e-10,
    )
    return cfg


def label(a, folder, spec, gpu):
    cfg = settings(a, spec)
    if (folder / "result.json").is_file():
        r = point(a, folder, spec, profile=cfg, cached_only=True)
    else:
        with lease(gpu):
            r = point(a, folder, spec, profile=cfg, timeout=14400)
    write(folder / "audit.json", audit(folder))
    return r


def snapshot(name, seed, step):
    mat, a, rows, files = trajectory(name, seed)
    if mat.split != "pool":
        raise ValueError("Reserved material")
    rec = read(material_paths(name, seed)[1] / "screen.json")
    if (
        not rec["passed"]
        or rec["source"] != files
        or step <= (20000 if mat.stage >= 5 else 10000)
    ):
        raise ValueError("Require accepted production trajectory")
    row = next(r for r in rows if r["step"] == step)
    a.positions[:] = row["x"]
    a.wrap()
    return a


def convergence(name, gpu):
    mat = MATERIALS[INDEX[name]]
    if mat.split != "pool":
        raise ValueError("Reserved material")
    seed = 9400 + INDEX[name]
    if mat.stage <= 4:
        screen(name, seed)
    base = bounds(name)
    high = tuple(math.ceil(1.25 * v) for v in base[:2]) + (1,)
    folder = STUDY / name / "convergence"
    changes = []
    for step in (25000, 35000) if mat.stage >= 5 else (12500, 17500):
        a = snapshot(name, seed, step)
        path = folder / str(step)
        lo = label(a, path / "base", base, gpu)
        hi = label(a, path / "tight", high, gpu)
        changes.append(difference(lo, hi))
    delta = abs(changes[0]["energy_shift"] - changes[1]["energy_shift"])
    if not (all(map(accurate, changes)) and delta <= 2):
        write(folder / "rejected.json", {"cutoff": changes, "relative_meV_atom": delta})
        raise ValueError("Cutoff failure")
    mesh = label(a, path / "mesh", (*base[:2], 2), gpu)
    kd = difference(lo, mesh)
    result = {
        "passed": accurate(kd),
        "spec": base,
        "cutoff": changes,
        "relative_meV_atom": delta,
        "mesh": kd,
        "trajectory": sha256(material_paths(name, seed)[1] / "screen.json"),
    }
    write(folder / "decision.json", result)
    print(result)
    if not result["passed"]:
        raise ValueError("Mesh failure")


if __name__ == "__main__":
    for name in sys.argv[2:]:
        convergence(name, int(sys.argv[1]))
