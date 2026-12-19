"""Standalone optional OpenMM 8.4 / CUDA 13 worker. Requires only NumPy and OpenMM."""

import importlib.metadata as metadata
from pathlib import Path
import json
import sys
from time import perf_counter
import numpy as np


def replace_pme(system):
    """Return a converted copy. Retain bonded forces, groups, cutoff and tail."""
    import openmm as mm
    import nv_openmm_plugin as nv

    if metadata.version("nv-openmm-plugin") != "0.3.5":
        raise ValueError("Require the tested cuPotential plugin 0.3.5")
    clone = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    sources = [
        (i, f)
        for i, f in enumerate(clone.getForces())
        if isinstance(f, mm.NonbondedForce)
    ]
    if len(sources) != 1 or any(
        not isinstance(
            f, (mm.NonbondedForce, mm.HarmonicBondForce, mm.HarmonicAngleForce)
        )
        for f in clone.getForces()
    ):
        raise ValueError("Require a single standard water nonbonded force")
    index, source = sources[0]
    if (
        source.getNonbondedMethod() != mm.NonbondedForce.PME
        or source.getNumParticleParameterOffsets()
        or source.getNumExceptionParameterOffsets()
        or source.getReciprocalSpaceForceGroup() != -1
    ):
        raise ValueError("Require unsplit standard PME without parameter offsets")
    if source.getEwaldErrorTolerance() != 5e-4:
        raise ValueError(
            "cuPotential 0.3.5 requires 5e-4. Keep stricter original models unchanged."
        )
    force = nv.NonbondedForce(
        source, nv.NonbondedForce.AutoBoxSafety, nv.NonbondedForce.PME
    )
    force.setForceGroup(source.getForceGroup())
    clone.removeForce(index)
    clone.addForce(force)
    return clone


def evaluate(system, xyz, engine, repeats, blocks):
    import openmm as mm
    from openmm import unit

    # Diagnostic branch operates on a fresh deserialization in an isolated worker.
    if engine in ("cupotential", "matched"):
        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce):
                force.setEwaldErrorTolerance(5e-4)
    if engine == "cupotential":
        system = replace_pme(system)
    elif engine not in ("mixed", "double", "matched"):
        raise ValueError("Unknown accelerator")
    integrator = mm.VerletIntegrator(0.00025 * unit.picosecond)
    platform = mm.Platform.getPlatformByName(
        "Reference" if engine == "double" else "CUDA"
    )
    precision = "double" if engine == "double" else "mixed"
    ctx = mm.Context(
        system,
        integrator,
        platform,
        {}
        if engine == "double"
        else dict(DeviceIndex="0", Precision=precision, DeterministicForces="true"),
    )

    def predict(x):
        ctx.setPositions(x * unit.nanometer)
        state = ctx.getState(getEnergy=True, getForces=True)
        unit_e = unit.kilojoule_per_mole
        return state.getPotentialEnergy().value_in_unit(unit_e), state.getForces(
            asNumpy=True
        ).value_in_unit(unit_e / unit.nanometer)

    energies, forces = zip(*(predict(x) for x in xyz), strict=True)
    times = []
    for block in range(0 if engine == "double" else blocks):
        data = []
        for i in range(repeats + 3):
            start = perf_counter()
            predict(xyz[i % len(xyz)])
            if i >= 3:
                data.append(1000 * (perf_counter() - start))
        times.append(float(np.median(data)))
    if not np.isfinite(energies).all() or not np.isfinite(forces).all():
        raise ValueError("Nonfinite result")
    if np.max(np.abs(forces)) > 1e5 or np.max(np.abs(energies)) / len(xyz[0]) > 1e4:
        raise ValueError("Implausible flexible-water results")
    return dict(
        energy=list(energies),
        forces=np.asarray(forces).tolist(),
        median_ms=times,
        precision=precision,
        tolerance=5e-4 if engine in ("cupotential", "matched") else 1e-8,
        device="Reference"
        if engine == "double"
        else platform.getPropertyValue(ctx, "DeviceName"),
    )


def main(folder, engine, repeats, blocks):
    import openmm as mm

    versions = {
        k: metadata.version(k) for k in ("openmm", "OpenMM-CUDA-13", "nv-openmm-plugin")
    }
    if versions["openmm"] != "8.4.0" or versions["OpenMM-CUDA-13"] != "8.4.0":
        raise ValueError("Require matching OpenMM 8.4.0 and CUDA 13 plugin")
    systems = json.loads((folder / "systems.json").read_text())
    rows = []
    for group in systems:
        system = mm.XmlSerializer.deserialize(group["xml"])
        rows.append(evaluate(system, np.array(group["xyz"]), engine, repeats, blocks))
    target = folder / (engine + ".json")
    temp = target.with_suffix(".tmp")
    with temp.open("w") as f:
        json.dump(
            dict(
                versions=versions,
                rows=rows,
                platform="Reference" if engine == "double" else "CUDA",
            ),
            f,
            allow_nan=False,
        )
    temp.replace(target)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
