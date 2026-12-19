"""Engineering NVT/NPT/NVE pilots, separate from G3 production sampling."""

import csv
import json
import time
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read
from ase.io.trajectory import Trajectory

from compact_mlff.data.split import sha256
from compact_mlff.resources import gpu_serialized, run_logged, utc

from .md import summarize_md
from .safety import (
    NativeMDHealth,
    complete_tail,
    inspect_state,
    latest_xyz,
    neutrality_of,
)
from .velocities import thermalize_momenta


def pressure_targets(pressure_bar):
    if not np.isfinite(pressure_bar) or pressure_bar <= 0:
        raise ValueError("Finite positive pressure in bar required")
    return {
        "ASE_eV_per_A3": float(pressure_bar * units.bar),
        "GPUMD_GPa": float(pressure_bar * 1e-4),
    }


def check_pilot_temperature(path, maximum_K=10000):
    lines = [
        line
        for line in complete_tail(path)
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if lines:
        temperature = float(lines[-1].split()[0])
        if not np.isfinite(temperature) or temperature > maximum_K:
            raise RuntimeError("Diverging pilot temperature")


def initialize_pilot_state(system, temperature_K, seed):
    atoms = system.copy()
    # Canonical ExtXYZ keeps DFT force labels in a custom array. They are
    # references, not current forces, and must not enter trajectory safety.
    for name in ["force", "forces"]:
        atoms.arrays.pop(name, None)
    thermalize_momenta(
        atoms, temperature_K=temperature_K, rng=np.random.default_rng(seed)
    )
    return atoms


def pilot_snapshot(atoms, stage, step, energy, forces, stress):
    """Store measured properties without changing the live calculator's inputs."""
    from ase.calculators.singlepoint import SinglePointCalculator

    frame = atoms.copy()
    frame.info.update(pilot_stage=stage, pilot_step=step)
    frame.calc = SinglePointCalculator(
        frame, energy=energy, forces=forces, stress=stress
    )
    return frame


def native_pilot_commands(artifact, protocol):
    p = protocol["pilot"]
    dt = p["timestep_fs"]
    temperature = protocol["state"]["temperature_K"]
    pressure = pressure_targets(protocol["state"]["pressure_bar"])["GPUMD_GPa"]
    tdamp = p["thermostat_damping_fs"] / dt
    pdamp = p["barostat_damping_fs"] / dt
    if pdamp < 200:
        raise ValueError("GPUMD MTTK pperiod must be at least 200 timesteps")
    commands = [f"potential {artifact.model_path}"]
    if artifact.backend == "qnep":
        commands += ["kspace ewald"]
    commands += [f"time_step {dt}"]
    stages = [
        (
            f"ensemble nvt_mttk temp {temperature} {temperature} tperiod {tdamp}",
            p["nvt_steps"],
        ),
        (
            f"ensemble npt_mttk temp {temperature} {temperature} tperiod {tdamp} iso {pressure} {pressure} pperiod {pdamp}",
            p["npt_steps"],
        ),
        ("ensemble nve", p["nve_steps"]),
    ]
    for ensemble, steps in stages:
        # GPUMD Measure::post_run clears measurement actions after EACH run.
        # The files append, but the dump declarations do not persist.
        commands += [
            ensemble,
            "dump_thermo 1",
            "dump_xyz 1 trajectory.xyz precision double velocity force"
            + (" charge" if artifact.backend == "qnep" else ""),
            f"run {steps}",
        ]
    return "\n".join(commands) + "\n"


def _summary(rows, stage):
    selected = [r for r in rows if r["stage"] == stage]
    result = {"samples": len(selected)}
    for key in ["temperature_K", "density_kg_per_m3", "pressure_bar", "volume_A3"]:
        values = np.asarray([r[key] for r in selected])
        result[key] = {
            "mean": float(values.mean()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }
    return result


def _run_mace(artifact, atoms, protocol, out):
    import torch
    from ase.md.nose_hoover_chain import IsotropicMTKNPT, NoseHooverChainNVT
    from ase.md.verlet import VelocityVerlet
    from mace.calculators import MACECalculator

    from compact_mlff.backends.les import (
        assert_model_architecture,
        check_les_environment,
    )

    atoms.calc = MACECalculator(
        model_paths=str(artifact.model_path), device="cuda", default_dtype="float64"
    )
    assert_model_architecture(atoms.calc.models[0], artifact.metadata["config"])
    if artifact.metadata["config"].get("architecture") == "MACELES":
        check_les_environment()
    if next(atoms.calc.models[0].parameters()).device.type != "cuda":
        raise RuntimeError("CUDA force inference required")
    p = protocol["pilot"]
    dt = p["timestep_fs"]
    t = protocol["state"]["temperature_K"]
    target = pressure_targets(protocol["state"]["pressure_bar"])
    volume0 = atoms.get_volume()
    rows = []
    elapsed = {}
    global_step = 0
    mass = atoms.get_masses().sum() * units._amu
    with Trajectory(out / "trajectory.traj", "w") as trajectory:
        for stage, count in [
            ("NVT", p["nvt_steps"]),
            ("NPT", p["npt_steps"]),
            ("NVE", p["nve_steps"]),
        ]:
            initial_nve_total = None
            last_frame = None
            if stage == "NVT":
                dynamics = NoseHooverChainNVT(
                    atoms,
                    dt * units.fs,
                    temperature_K=t,
                    tdamp=p["thermostat_damping_fs"] * units.fs,
                )
            elif stage == "NPT":
                dynamics = IsotropicMTKNPT(
                    atoms,
                    dt * units.fs,
                    temperature_K=t,
                    pressure_au=target["ASE_eV_per_A3"],
                    tdamp=p["thermostat_damping_fs"] * units.fs,
                    pdamp=p["barostat_damping_fs"] * units.fs,
                )
            else:
                dynamics = VelocityVerlet(atoms, dt * units.fs)
            start_step = global_step

            def observe(stage=stage, start_step=start_step, dynamics=dynamics):
                nonlocal initial_nve_total, last_frame
                forces = atoms.get_forces()
                e, ke = atoms.get_potential_energy(), atoms.get_kinetic_energy()
                volume = atoms.get_volume()
                if (
                    not np.isfinite([e, ke, volume]).all()
                    or not np.isfinite(forces).all()
                ):
                    raise RuntimeError("Nonfinite pilot state")
                if stage == "NVE":
                    if initial_nve_total is None:
                        initial_nve_total = e + ke
                    if abs(e + ke - initial_nve_total) / len(atoms) > 10:
                        raise RuntimeError("Diverging pilot NVE energy")
                distance, maxforce = inspect_state(atoms)
                if not 0.5 * volume0 < volume < 1.5 * volume0:
                    raise RuntimeError(
                        "Pilot volume left predeclared engineering safety bounds"
                    )
                temperature = atoms.get_temperature()
                stress = atoms.get_stress()
                pressure = (
                    -float(
                        np.trace(atoms.get_stress(voigt=False, include_ideal_gas=True))
                    )
                    / 3
                    / units.bar
                )
                if (
                    not np.isfinite([temperature, pressure]).all()
                    or temperature > 10000
                ):
                    raise RuntimeError("Diverging pilot temperature or pressure")
                step = start_step + dynamics.nsteps
                rows.append(
                    {
                        "stage": stage,
                        "step": step,
                        "time_fs": step * dt,
                        "potential_eV_shifted": e,
                        "kinetic_eV": ke,
                        "temperature_K": temperature,
                        "pressure_bar": pressure,
                        "volume_A3": volume,
                        "density_kg_per_m3": mass / (volume * 1e-30),
                        "minimum_distance_A": distance,
                        "maximum_force_eV_per_A": maxforce,
                    }
                )
                last_frame = pilot_snapshot(atoms, stage, step, e, forces, stress)
                trajectory.write(last_frame)

            dynamics.attach(observe, interval=1)
            torch.cuda.synchronize()
            start = time.perf_counter()
            dynamics.run(count)
            torch.cuda.synchronize()
            elapsed[stage] = time.perf_counter() - start
            global_step += count
            with Trajectory(out / f"{stage}_final.traj", "w") as checkpoint:
                checkpoint.write(last_frame)
    return rows, {
        "engine": "ASE NoseHooverChainNVT / IsotropicMTKNPT / VelocityVerlet with CUDA forces",
        "stage_wall_seconds": elapsed,
        "stage_steps_per_second": {
            stage: p[stage.lower() + "_steps"] / seconds
            for stage, seconds in elapsed.items()
        },
        "gpu": torch.cuda.get_device_name(0),
        "thermostat_chain_length": 3,
        "barostat_chain_length": 3,
        "trajectory_snapshot": "Copy with measured energy, forces and potential stress; live metadata unchanged",
        "restart_scope": "Final phase structures/momenta saved; thermostat-chain state not serialized; no continuous-chain restart claim",
    }


def _run_native(artifact, atoms, protocol, out):
    from calorine.gpumd import write_xyz

    from compact_mlff.backends.nep import GPUMD, ROOT, NEPBackend, verify_nep_header

    if not NEPBackend().check_environment().available:
        raise RuntimeError("Pinned native source/binaries unavailable")
    capability = json.loads((ROOT / "runs/p0/capabilities.json").read_text())["gpumd"]
    if sha256(GPUMD) != capability["binary_hashes"]["gpumd"]:
        raise RuntimeError("Native binary differs from verified capability build")
    verify_nep_header(artifact.model_path, artifact.backend == "qnep")
    write_xyz(out / "model.xyz", atoms)
    (out / "run.in").write_text(native_pilot_commands(artifact, protocol))
    health = NativeMDHealth(len(atoms), require_neutrality=artifact.backend == "qnep")
    volume0 = atoms.get_volume()

    def monitor(directory):
        health(directory)
        check_pilot_temperature(Path(directory) / "thermo.out")
        frame = latest_xyz(Path(directory) / "trajectory.xyz", len(atoms))
        if frame is not None and not 0.5 * volume0 < frame.get_volume() < 1.5 * volume0:
            raise RuntimeError(
                "Pilot volume left predeclared engineering safety bounds"
            )

    record = run_logged(
        [str(GPUMD)],
        out / "execution",
        cwd=out,
        gpu=True,
        health_check=monitor,
        poll_interval_seconds=0.1,
    )
    table = np.loadtxt(out / "thermo.out", ndmin=2)
    p = protocol["pilot"]
    count = p["nvt_steps"] + p["npt_steps"] + p["nve_steps"]
    if table.shape != (count, 18) or not np.isfinite(table).all():
        raise RuntimeError("Incomplete or incompatible GPUMD pilot thermodynamics")
    text = (out / "execution/stdout.log").read_text()
    if "number of GPUs = 1" not in text:
        raise RuntimeError("Native GPU execution not confirmed")
    frames = read(out / "trajectory.xyz", index=":", format="extxyz")
    if len(frames) != count:
        raise RuntimeError("Incomplete every-step native trajectory")
    rows = []
    mass = atoms.get_masses().sum() * units._amu
    for i, (thermo, frame) in enumerate(zip(table, frames)):
        distance, force = inspect_state(frame)
        if artifact.backend == "qnep":
            neutrality_of(frame)
        volume = abs(float(np.linalg.det(thermo[9:].reshape(3, 3))))
        if not 0.5 * volume0 < volume < 1.5 * volume0 or not np.isclose(
            volume, frame.get_volume(), rtol=1e-8
        ):
            raise RuntimeError("Native pilot volume inconsistent or unsafe")
        if thermo[0] > 10000:
            raise RuntimeError("Diverging pilot temperature")
        stage = (
            "NVT"
            if i < p["nvt_steps"]
            else "NPT"
            if i < p["nvt_steps"] + p["npt_steps"]
            else "NVE"
        )
        rows.append(
            {
                "stage": stage,
                "step": i + 1,
                "time_fs": (i + 1) * p["timestep_fs"],
                "potential_eV_shifted": float(thermo[2]),
                "kinetic_eV": float(thermo[1]),
                "temperature_K": float(thermo[0]),
                "pressure_bar": float(thermo[3:6].mean() * 1e4),
                "volume_A3": volume,
                "density_kg_per_m3": mass / (volume * 1e-30),
                "minimum_distance_A": distance,
                "maximum_force_eV_per_A": force,
            }
        )
    return rows, {
        "engine": "GPUMD 5.9.1 native nvt_mttk / isotropic npt_mttk / nve",
        "native_process_wall_seconds": record["elapsed_s"],
        "gpu": "Confirmed native GPU, see execution/stdout.log",
        "thermostat_chain_length": 4,
        "barostat_chain_length": 4,
        "health": health.report(),
        "pressure_convention": "Native compressive-positive thermo diagonal in GPa including kinetic contribution",
    }


@gpu_serialized
def run_application_pilot(artifact, system, protocol, stress_report, directory):
    if artifact.metadata.get("residual"):
        raise ValueError(
            "Residual student alone is not a total potential; use the composed calculator"
        )
    if protocol["state"]["charge_e"] != 0 or protocol["state"]["pbc"] != [
        True,
        True,
        True,
    ]:
        raise ValueError("Neutral fully periodic water only")
    if (
        not system.pbc.all()
        or set(system.numbers) != {1, 8}
        or sum(system.numbers == 1) != 2 * sum(system.numbers == 8)
    ):
        raise ValueError(
            "Pilot requires a fully periodic stoichiometric H/O water structure"
        )
    if artifact.backend not in {"mace", "nep", "qnep"}:
        raise ValueError("Unsupported pilot runtime")
    t = protocol["state"]["temperature_K"]
    if not np.isfinite(t) or t <= 0:
        raise ValueError("Finite positive target temperature required")
    pressure_targets(protocol["state"]["pressure_bar"])
    if stress_report.get("status") != "PASS" or stress_report.get(
        "model_sha256"
    ) != sha256(artifact.model_path):
        raise ValueError("A passing stress check bound to this model is required")
    p = protocol["pilot"]
    for key in ["nvt_steps", "npt_steps", "nve_steps"]:
        if type(p[key]) is not int or p[key] < 2:
            raise ValueError("Explicit finite stage workloads required")
    for key in ["timestep_fs", "thermostat_damping_fs", "barostat_damping_fs"]:
        if not np.isfinite(p[key]) or p[key] <= 0:
            raise ValueError("Finite positive timestep/damping required")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    (out / "pilot_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    # Both pinned MTTK implementations thermostat 3N DOF, without COM constraint.
    atoms = initialize_pilot_state(
        system, protocol["state"]["temperature_K"], p["seed"]
    )
    rows, engine = (_run_mace if artifact.backend == "mace" else _run_native)(
        artifact, atoms, protocol, out
    )
    with (out / "pilot_trace.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    nve = [r for r in rows if r["stage"] == "NVE"]
    drift = summarize_md(
        [r["time_fs"] for r in nve],
        [r["potential_eV_shifted"] for r in nve],
        [r["kinetic_eV"] for r in nve],
        len(atoms),
    )
    report = {
        "status": "PASS",
        "completed_utc": utc(),
        "G3": False,
        "model_sha256": sha256(artifact.model_path),
        "backend": artifact.backend,
        "model_family": artifact.metadata.get("model_family", artifact.backend),
        "atoms": len(atoms),
        "stress_check": stress_report,
        "engine": engine,
        "stages": {stage: _summary(rows, stage) for stage in ["NVT", "NPT", "NVE"]},
        "NVE_only_drift": drift,
        "pressure_targets": pressure_targets(protocol["state"]["pressure_bar"]),
        "temperature_dof": 3 * len(atoms),
        "initial_COM_removed": False,
        "trajectory_stride": 1,
        "atomic_masses_u": atoms.get_masses().tolist(),
        "scope": "Short engineering/resource pilot only. Density/pressure summaries are not equilibrated property estimates or acceptance evidence.",
        "safety": {
            "volume_ratio_bounds": [0.5, 1.5],
            "maximum_temperature_K": 10000,
            "maximum_force_eV_per_A": 1000,
            "minimum_distance_A": 0.35,
        },
    }
    (out / "pilot_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
