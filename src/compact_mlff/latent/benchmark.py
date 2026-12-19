"""Numerical and timing checks on one periodic development frame."""

from time import perf_counter

import numpy as np
import torch
from ase import units
from ase.io.trajectory import Trajectory
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from ..physics.water import infer_molecules, validate_molecules
from .model import graph


def numerical(calc, a):
    a = a.copy()
    a.calc = calc
    f = a.get_forces()
    s = a.get_stress(voigt=False)
    residuals = []
    for h in [1.0e-4, 1.0e-5]:
        energies = []
        strained = []
        for sign in [1, -1]:
            b = a.copy()
            b.calc = calc
            b.positions[0, 0] += sign * h
            energies.append(
                float(
                    calc.model.predict(
                        graph(b, calc.model.config, calc.model.centers.device)
                    )[0].detach()
                )
            )
            b = a.copy()
            strain = np.eye(3)
            strain[0, 0] += sign * h
            b.set_cell(b.cell.array @ strain, scale_atoms=True)
            strained.append(
                float(
                    calc.model.predict(
                        graph(b, calc.model.config, calc.model.centers.device)
                    )[0].detach()
                )
            )
        residuals.append(
            dict(
                h=h,
                force=abs((energies[0] - energies[1]) / (2 * h) + float(f[0, 0])),
                stress=abs(
                    (strained[0] - strained[1]) / (2 * h * a.get_volume())
                    - float(s[0, 0])
                ),
            )
        )
    if not (residuals[-1]["force"] < 2.0e-6 and residuals[-1]["stress"] < 1.0e-7):
        raise ValueError(f"Finite differences failed {residuals}")
    return residuals


def benchmark(folder, calc, atoms, steps):
    checks = numerical(calc, atoms)
    model = calc.model
    device = model.centers.device
    g = graph(atoms, model.config, device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    calls = []
    for _ in range(2):
        model.predict(g)
    for _ in range(5):
        sync()
        start = perf_counter()
        model.predict(g)
        sync()
        calls.append(1000 * (perf_counter() - start))
    a = atoms.copy()
    molecules = infer_molecules(a)
    MaxwellBoltzmannDistribution(a, temperature_K=300, rng=np.random.default_rng(37123))
    Stationary(a)
    a.calc = calc
    dyn = VelocityVerlet(a, timestep=0.25 * units.fs)
    initial = a.get_total_energy()
    dyn.run(2)
    rates = []
    energy = []
    for _ in range(3):
        sync()
        start = perf_counter()
        dyn.run(steps)
        sync()
        rates.append(steps / (perf_counter() - start))
        energy.append(a.get_total_energy())
    with Trajectory(folder / "endpoint.traj", "w", a) as traj:
        traj.write()
    try:
        validate_molecules(a, molecules)
        topology = all(
            set(x[1:]) == set(y[1:]) for x, y in zip(molecules, infer_molecules(a))
        )
    except ValueError:
        topology = False
    return dict(
        checks=checks,
        edges=len(g[3][0]),
        cached_force_ms=calls,
        steps_s=rates,
        drift_meV_atom=1000 * (energy[-1] - initial) / len(a),
        topology=topology,
        energies_eV=[initial, *energy],
        temperature_K=a.get_temperature(),
    )
