"""Timing includes ASE, coordinate updates and device transfers. No cached predictions."""

import time
import numpy as np
from ase import units
from ase.md.verlet import VelocityVerlet
from ..portable.checks import evaluate
from ..science.grouped import metrics


def errors(calc, frames, limits):
    rows = []
    for f in frames:
        a = f.atoms
        e, force = evaluate(a, calc)
        delta = (force - a.get_forces()) * 1000
        rows.append(
            dict(
                id=f.id,
                group=f.parent,
                system=f.system,
                energy_meV_atom=float(1000 * (e - a.get_potential_energy()) / len(a)),
                force_meV_A=float(np.sqrt(np.mean(delta**2))),
                worst_meV_A=float(abs(delta).max()),
            )
        )
    return dict(**metrics(rows, limits), rows=rows)


def profile(calc, a, device, repeats, dt, md=False):
    if device == "cuda":
        import torch

        sync = torch.cuda.synchronize
        sync()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    else:
        sync = lambda: None
    b = a.copy()
    b.calc = calc
    rng = np.random.default_rng(42)
    variations = rng.normal(scale=0.002, size=(repeats + 3, len(b), 3))
    times = []
    for i, v in enumerate(variations):
        sync()
        t = time.perf_counter()
        b.positions[:] = a.positions + v
        b.get_forces()
        sync()
        if i >= 3:
            times.append(1000 * (time.perf_counter() - t))
    stats = dict(
        atoms=len(a),
        repeats=repeats,
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        atoms_per_second=float(1000 * len(a) / np.median(times)),
    )
    if md:
        b.set_velocities(
            rng.normal(size=(len(b), 3))
            * np.sqrt(units.kB * 300 / b.get_masses()[:, None])
        )
        dyn = VelocityVerlet(b, dt * units.fs)
        initial = b.get_total_energy()
        sync()
        t = time.perf_counter()
        dyn.run(repeats)
        sync()
        sps = repeats / (time.perf_counter() - t)
        stats.update(
            steps_per_second=sps,
            ns_day=sps * 86400 * dt * 1.0e-6,
            md_delta_meV_atom=float(
                1000 * abs(b.get_total_energy() - initial) / len(b)
            ),
        )
    stats["peak_gpu_bytes"] = (
        int(torch.cuda.max_memory_allocated() - before) if device == "cuda" else 0
    )
    return stats
