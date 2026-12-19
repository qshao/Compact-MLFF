"""Bounded model search, deployment measurements and development stability checks."""

import tracemalloc
from itertools import product
from time import perf_counter

import numpy as np
from ase import units
from ase.md.verlet import VelocityVerlet

from .schema import fields, number


def expand(cfg):
    if "search" not in cfg:
        return
    s = cfg["search"]
    fields(
        s,
        ["objective", "trials"],
        [
            "widths",
            "radial",
            "depths",
            "angular",
            "cutoffs",
            "max_bytes",
            "max_ms",
            "max_workspace_bytes",
            "md_steps",
            "dt_fs",
            "drift_meV_atom",
            "native",
        ],
    )
    if s["objective"] not in ("bytes", "latency"):
        raise ValueError("Use bytes or latency")
    number(s["trials"], "trials", True)
    for k in ("max_bytes", "max_workspace_bytes", "max_ms", "md_steps", "dt_fs", "drift_meV_atom"):
        if k in s:
            number(s[k], k, k in ("max_bytes", "max_workspace_bytes", "md_steps"))
    if "drift_meV_atom" in s and not s.get("md_steps"):
        raise ValueError("Stability threshold requires md_steps")
    grid = [
        s.get(k, default)
        for k, default in [
            ("widths", [8, 16, 32, 64]),
            ("radial", [4, 8]),
            ("depths", [1, 2]),
            ("angular", [False, True]),
            ("cutoffs", [0.8 * cfg["cutoff"], cfg["cutoff"]]),
        ]
    ]
    if any(not isinstance(x, list) or not x or len(x) > 64 or len(set(x)) != len(x) for x in grid):
        raise ValueError("Supply one to 64 distinct choices per dimension")
    if any(type(v) != bool for v in grid[3]):
        raise ValueError("angular values must be booleans")
    for axis, limit in zip(grid[:3], (256, 64, 5), strict=True):
        if any(number(v, "grid size", True) > limit for v in axis):
            raise ValueError("Excessive architecture size")
    for v in grid[4]:
        number(v, "cutoff")
    if np.prod([len(x) for x in grid]) > 100000:
        raise ValueError("Reduce search grid to 100000 combinations or fewer")
    options = []
    for w, r, d, a, c in product(*grid):
        options.append(dict(family="network", width=w, radial=r, depth=d, angular=a, cutoff=c))
    for family, steps in s.get("native", {}).items():
        if family not in ("nep", "qnep", "mace", "mace_les"):
            raise ValueError("Unknown native search family")
        for width in grid[0]:
            options.append(dict(family=family, width=width, steps=steps))
    if "max_workspace_bytes" in s and (
        s.get("native")
        or any(
            m["family"] != "network" and m["family"] != "pair"
            for m in cfg.get("models", {}).values()
        )
    ):
        raise ValueError("Workspace caps apply to portable CPU models only")
    # Include both ends and a seeded subset of intermediate complexities.
    rng = np.random.default_rng(cfg["seed"])
    order = (
        [0, len(options) - 1, *(rng.permutation(max(len(options) - 2, 0)) + 1)]
        if len(options) > 1
        else [0]
    )
    models = cfg.setdefault("models", {})
    for i, index in enumerate(order[: s["trials"]]):
        name = f"auto{i:03}"
        if name in models:
            raise ValueError("Reserved auto candidate name")
        models[name] = options[index]


def profile(calc, validation, s, model_bytes):
    from .models import predict

    measurements = []
    peak = 0
    drift = 0.0
    stable = True
    for f in validation:
        a = f.atoms.copy()
        predict(calc, a)
        times = []
        for _ in range(3):
            calc.reset()
            if hasattr(calc, "engine"):
                calc.engine.reset()
            begin = perf_counter()
            predict(calc, a)
            times.append((perf_counter() - begin) * 1000)
        measurements.append(float(np.median(times)))
        if not hasattr(calc, "engine"):
            tracemalloc.start()
            try:
                calc.reset()
                predict(calc, a)
                peak = max(peak, tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        if s.get("md_steps"):
            a.calc = calc
            a.set_momenta(np.zeros((len(a), 3)))
            initial = a.get_total_energy()
            integrator = VelocityVerlet(a, s.get("dt_fs", 0.1) * units.fs)
            try:
                for _ in range(s["md_steps"]):
                    integrator.run(1)
                    delta = 1000 * abs(a.get_total_energy() - initial) / len(a)
                    if (
                        not np.isfinite(delta)
                        or np.max(np.linalg.norm(a.positions - f.atoms.positions, axis=1)) > 0.5
                    ):
                        stable = False
                        break
                    drift = max(drift, delta)
            except (ValueError, FloatingPointError, OverflowError):
                stable = False
    ms = float(np.mean(measurements))
    failed = [
        key
        for key, val in (
            ("max_bytes", model_bytes),
            ("max_workspace_bytes", peak),
            ("max_ms", ms),
            ("drift_meV_atom", drift),
        )
        if key in s and val > s[key]
    ]
    if not stable:
        failed.append("md_guard")
    return dict(
        objective=s["objective"],
        ms=ms,
        workspace_bytes=peak or None,
        md_steps=s.get("md_steps", 0),
        max_drift_meV_atom=drift if s.get("md_steps") else None,
        rejected=failed,
    )
