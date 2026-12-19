"""Controlled classical PME comparison. Never alters a neural or residual training recipe."""

from pathlib import Path
import subprocess
import fcntl
import numpy as np
from ase import units
from ..study.storage import read, write, inventory
from ..study.bundle import device
from ..study.inputs import load_inputs
from ..auto.workflow import verify_auto
from ..data.split import sha256
from .openmm_water import OpenMMWater, OpenMMWaterRecipe
from .water import infer_molecules, validate_molecules, whole_positions
from .base import content_hash


def whole_water(atoms, replicate=1):
    """Keep O-H pairs together for intramolecular exceptions and supercells."""
    molecules = infer_molecules(atoms)
    a = atoms.copy()
    a.positions[:] = whole_positions(a, molecules)
    if replicate > 1:
        n = len(a)
        a = a.repeat((replicate,) * 3)
        molecules = [
            tuple(i + j * n for i in mol)
            for j in range(replicate**3)
            for mol in molecules
        ]
    validate_molecules(a, molecules)
    return a, molecules


def systems(frames, replicate=1):
    import openmm as mm

    ref = OpenMMWater(OpenMMWaterRecipe(platform="Reference"))
    groups = {}
    try:
        for f in frames:
            a, molecules = whole_water(f.atoms, replicate)
            (_, _, system), rotation, order = ref._context(a, molecules)
            xml = mm.XmlSerializer.serialize(system)
            group = groups.setdefault(content_hash(xml), dict(xml=xml, ids=[], xyz=[]))
            group["ids"].append(f.id)
            group["xyz"].append(((a.positions @ rotation.T)[order] * 0.1).tolist())
    finally:
        ref.close()
    return list(groups.values())


def compare(baseline, candidate, limits):
    e = f = 0.0
    ratios = []
    if not baseline["rows"]:
        raise ValueError("Missing frames")
    for ref, other in zip(baseline["rows"], candidate["rows"], strict=True):
        energy = np.array(ref["energy"])
        forces = np.array(ref["forces"])
        if (
            forces.ndim != 3
            or forces.shape[0] != len(energy)
            or forces.shape[2] != 3
            or forces.shape != np.shape(other["forces"])
            or energy.shape != np.shape(other["energy"])
        ):
            raise ValueError("Mismatched outputs")
        de = np.abs(energy - other["energy"]) * units.kJ / units.mol / forces.shape[1]
        df = np.abs(forces - other["forces"]) * 0.1 * units.kJ / units.mol
        if not np.isfinite(de).all() or not np.isfinite(df).all():
            raise ValueError("Nonfinite outputs")
        e = max(e, float(de.max()))
        f = max(f, float(df.max()))
        if baseline.get("platform") != "Reference":
            x, y = np.asarray(ref["median_ms"]), np.asarray(other["median_ms"])
            if (
                x.shape != y.shape
                or x.ndim != 1
                or len(x) < 3
                or np.any(x <= 0)
                or np.any(y <= 0)
            ):
                raise ValueError("Invalid timing samples")
            ratios.extend((x / y).tolist())
    if ratios and (not np.isfinite(ratios).all() or min(ratios) <= 0):
        raise ValueError("Missing timing samples")
    passed = e <= limits["energy_eV_atom"] and f <= limits["force_eV_A"]
    speed = float(np.median(ratios)) if ratios else None
    return dict(
        max_energy_eV_atom=e,
        max_force_eV_A=f,
        within_tolerance=passed,
        median_speed_ratio=speed,
        faster_all_blocks=bool(min(ratios) > 1) if ratios else None,
    )


def benchmark(
    config, study, out, python, *, gpu, replicate=1, repeats=20, blocks=3, resume=False
):
    """Use only the tuning structures of a verified development study."""
    study, out = Path(study), Path(out)
    if type(replicate) != int or not 1 <= replicate <= 4:
        raise ValueError("Require a replication factor between 1 and 4")
    if repeats < 3 or blocks < 3 or out.resolve().is_relative_to(study.resolve()):
        raise ValueError("Require repeated timings outside the study")
    verify_auto(study)
    c = read(study / "protocol.json")
    cfg, frames, plan = load_inputs(Path(config), check_engines=False)
    if cfg != c["policy"] or plan["files"] != c["inputs"]:
        raise ValueError("Study input mismatch")
    tune = [f for f in frames if f.id in c["tune"]]
    if not tune or any(f.role != "pool" for f in tune):
        raise ValueError("Missing tuning pool")
    script = Path(__file__).with_name("cupo_worker.py")
    limits = dict(energy_eV_atom=1e-7, force_eV_A=1e-6)
    protocol = dict(
        study=sha256(study / "CONTENTS.json"),
        gpu=gpu,
        replicate=replicate,
        worker=sha256(script),
        adapter=sha256(__file__),
        launcher=sha256(Path(python)),
        frames=[f.id for f in tune],
        repeats=repeats,
        blocks=blocks,
        limits=limits,
    )
    if resume and not (out / "protocol.json").exists():
        raise ValueError("Require original protocol")
    out.mkdir(exist_ok=resume, parents=True)
    with device(gpu), (out / "benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "CONTENTS.json").exists():
            if read(out / "protocol.json") != protocol:
                raise ValueError("Changed inputs")
            return verify(out)
        write(out / "protocol.json", protocol)
        write(out / "systems.json", systems(tune, replicate))
        results = {}
        for engine in ("double", "mixed", "matched", "cupotential"):
            path = out / (engine + ".json")
            if not path.exists():
                print(engine, flush=True)
                subprocess.run(
                    [
                        str(Path(python).absolute()),
                        str(script),
                        str(out.absolute()),
                        engine,
                        str(repeats),
                        str(blocks),
                    ],
                    check=True,
                )
            results[engine] = read(path)
        report = summarize(results, limits)
        write(out / "comparison.json", report)
        write(out / "CONTENTS.json", inventory(out))
        return report


def summarize(results, limits):
    if any(d["versions"] != results["double"]["versions"] for d in results.values()):
        raise ValueError("Different worker versions")
    return dict(
        scope="flexible TIP3P energy and force calls only",
        limits=limits,
        comparisons={
            k: compare(results["double"], results[k], limits)
            for k in ("mixed", "cupotential")
        },
        matched_mixed_5e4=compare(results["matched"], results["cupotential"], limits),
        reference_unchanged=True,
        selected="double",
        reference_platform="Reference",
        application_validated=False,
    )


def verify(out):
    out = Path(out)
    if inventory(out) != read(out / "CONTENTS.json"):
        raise ValueError("Changed benchmark evidence")
    data = {
        key: read(out / (key + ".json"))
        for key in ("double", "mixed", "matched", "cupotential")
    }
    if data["double"].get("platform") != "Reference":
        raise ValueError("Require independent OpenMM Reference backend")
    result = summarize(data, read(out / "protocol.json")["limits"])
    if result != read(out / "comparison.json"):
        raise ValueError("Inconsistent accelerator report")
    return result
