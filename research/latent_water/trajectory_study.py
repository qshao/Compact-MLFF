"""Direct PME validation and matched NVE trajectories on two development boxes."""

import os
import sys
import time
from pathlib import Path

import numpy as np
from compact_mlff.data.split import sha256
from compact_mlff.latent import graph
from compact_mlff.latent.experiment import inputs, load_calculator
from compact_mlff.physics.water import infer_molecules
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from common import ROOT
from lammps_water import session


class LostBond(Exception):
    pass


class Monitor:
    def __init__(self, a):
        groups = np.array(infer_molecules(a))
        self.o = np.repeat(groups[:, 0], 2)
        self.h = groups[:, 1:].ravel()
        self.cell = a.cell.array
        self.inv = np.linalg.inv(self.cell)
        if np.max(abs(self.cell - np.diag(np.diag(self.cell)))) > 1.0e-5:
            raise ValueError("Bond monitor requires near-orthogonal geometry")
        self.history = []

    def __call__(self, step, x, values):
        delta = x[self.h] - x[self.o]
        r = np.linalg.norm(delta - np.rint(delta @ self.inv) @ self.cell, axis=1)
        self.history.append(
            [step, r.min(), r.max(), values[1], np.max(abs(values[2:]))]
        )
        if r.min() < 0.5 or r.max() > 1.6:
            raise LostBond(f"O-H envelope failed on step {step}")


def trajectory(out, calc, a, steps):
    mon = Monitor(a)
    samples = []
    failed = None
    elapsed = 0.0
    with session(out, "graph", 0.5, "cuda", calc, a, mon) as (
        l,
        force,
        initial,
        topology,
    ):
        start = l.get_thermo("etotal")
        for step in range(100, steps + 1, 100):
            before = time.perf_counter()
            l.command("run 100 pre no post no")
            elapsed += time.perf_counter() - before
            if isinstance(force.error, LostBond):
                failed = str(force.error)
                break
            if force.error:
                raise force.error
            t = l.get_thermo("temp")
            delta = 1000 * (l.get_thermo("etotal") - start) / len(a)
            if not np.isfinite([delta, t]).all():
                raise ValueError("Nonfinite trajectory")
            samples.append([step, t, delta])
            if step % 500 == 0 or step == steps:
                current = force.check()
                try:
                    if infer_molecules(current) != topology:
                        failed = "O-H assignment changed"
                except ValueError as exc:
                    failed = str(exc)
                if failed:
                    break
        if not failed and force.calls != steps + 1:
            raise ValueError("Incorrect trajectory length")
        history = np.array(mon.history)
        np.save(out / "monitor.npy", history)
        return dict(
            steps=int(history[-1, 0]),
            failure=failed,
            samples=samples,
            checks=force.checks,
            min_oh=float(history[:, 1].min()),
            max_oh=float(history[:, 2].max()),
            max_force=float(history[:, 4].max()),
            rebuilds=force.rebuilds,
            seconds=elapsed,
        )


def validate(calc, frames, fit, offset):
    energies = []
    forces = []
    for a in frames:
        g = graph(a, calc.model.config, "cuda")
        e, f, _ = calc.model.predict(g)
        energies.append(
            (
                float(e.detach())
                + len(a) * (calc.offset - offset)
                - a.get_potential_energy()
            )
            / len(a)
        )
        forces.append(f.cpu().numpy() - a.arrays["force"])
    er = 1000 * np.sqrt(np.mean(np.square(energies)))
    fr = np.sqrt(np.mean(np.square(forces)))
    if not (
        abs(er - fit["energy_meV_atom"]) < 1.0e-8
        and abs(fr - fit["force_eV_A"]) < 1.0e-8
    ):
        raise ValueError(f"Cached validation mismatch {er} {fr}")
    a = frames[0].copy()
    a.calc = calc
    force = a.get_forces()[0, 0]
    fd = []
    for h in (1.0e-4, 1.0e-5):
        energies = []
        for sign in (1, -1):
            b = a.copy()
            b.positions[0, 0] += sign * h
            energies.append(
                float(
                    calc.model.predict(graph(b, calc.model.config, "cuda"))[0].detach()
                )
            )
        fd.append(abs(force + (energies[0] - energies[1]) / (2 * h)))
    if not fd[-1] < 2.0e-6:
        raise ValueError("Failed finite difference")
    return dict(
        e_rmse=er,
        f_rmse=fr,
        fd=fd,
        cache_energy_error=abs(er - fit["energy_meV_atom"]),
        cache_force_error=abs(fr - fit["force_eV_A"]),
    )


def run(fits, out):
    groups, offset = inputs(ROOT / "data/normalized/water_v1", 48, 12)
    frames = groups["valid"]
    ids = (0, 7)
    steps = 2000
    records = read(fits / "fits.json")
    if len(records) != 8:
        raise ValueError("Incomplete training")
    write(
        out / "protocol.json",
        dict(
            scripts={
                p: sha256(p)
                for p in ["trajectory_study.py", "lammps_water.py", "accelerated.py"]
            },
            fits=records,
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            steps=steps,
            starts=[frames[i].info["config_id"] for i in ids],
            velocity_seed=37123,
        ),
    )
    for name, digest in sorted(records.items()):
        fit = read(fits / name / "fit.json", digest)
        path = fits / name / "model.pt"
        if sha256(path) != fit["model"]:
            raise ValueError("Checkpoint changed")
        calc = load_calculator(path, "cuda")
        base = out / name
        if not (base / "validation.json").exists():
            write(base / "validation.json", validate(calc, frames, fit, offset))
        for i in ids:
            dest = base / str(i)
            if (dest / "result.json").exists():
                continue
            if dest.exists():
                dest.rename(base / f"incomplete-{i}-{time.time_ns()}")
            row = trajectory(dest, calc, frames[i], steps)
            write(dest / "result.json", row)
            print(
                name, i, row["steps"], row["failure"], row["samples"][-1:], flush=True
            )
    write(
        out / "complete.json",
        {str(p.relative_to(out)): sha256(p) for p in out.glob("*/*/result.json")},
    )


if __name__ == "__main__":
    with device(int(os.environ["CUDA_VISIBLE_DEVICES"])):
        run(Path("runs") / sys.argv[1], Path("runs") / sys.argv[2])
