"""Matched FP64 LAMMPS NVE with complete per-step energies and restart files."""

import gc
import sys
import time

import numpy as np
import torch
from ase.io.lammpsdata import write_lammps_data
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from lammps import lammps
from salt_common import MPA_HASH, lease, others
from salt_md import Teacher

from compact_mlff.study.storage import read, sha256, write

from . import cells, engine, local, mesh_cuda
from .fit import model_path
from .plan import END, OUT


def trace(path, start, end):
    records = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) == 5 and fields[0].isdigit() and start <= int(fields[0]) <= end:
            step = int(fields[0])
            values = list(map(float, fields[1:]))
            if step in records and records[step] != values:
                raise ValueError("Ambiguous thermo")
            records[step] = values
    if (
        sorted(records) != list(range(start, end + 1))
        or not np.isfinite(list(records.values())).all()
    ):
        raise ValueError(("Incomplete thermo", len(records), start, end))
    return np.array([records[k] for k in range(start, end + 1)])


def configure(lmp, folder, a, calc, state):
    if state is None:
        cmd = f"read_data {folder}/input.data"
    else:
        restart = folder / state["restart"]
        if sha256(restart) != state["sha"]:
            raise ValueError("Changed restart")
        cmd = f"read_restart {restart}"
    lmp.commands_string(f"""units metal
atom_style atomic
atom_modify sort 0 0.0
{cmd}
pair_style zero {calc.cutoff} full
pair_coeff * *
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
fix network all external pf/callback 1 1
fix_modify network energy yes
fix integrate all nve
timestep 0.001
thermo_style custom step temp pe ke etotal
thermo_modify format float %.17g
thermo 1
""")
    cb = engine.Matched(lmp, calc, a, "cuda", "graph")
    cb.closest = np.inf
    lmp.set_fix_external_callback("network", cb)
    lmp.command("run 0")
    cb.check()
    return cb


def run_cell(folder, a, calc, identity, steps):
    folder.mkdir(parents=True, exist_ok=True)
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(808))
    Stationary(a)
    if not (folder / "input.data").exists():
        tmp = folder / "input.tmp"
        with tmp.open("w") as fp:
            write_lammps_data(fp, a, masses=True, velocities=True)
        tmp.replace(folder / "input.data")
    identity = {**identity, "input": sha256(folder / "input.data")}
    write(folder / "identity.json", identity)
    if (folder / "result.json").exists():
        return read(folder / "result.json")
    checkpoint = folder / "state.json"
    state = read(checkpoint) if checkpoint.exists() else None
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        cb = configure(lmp, folder, a, calc, state)
        start = float(lmp.get_thermo("etotal"))
        n = 0
        blocks = []
        if state:
            n = state["step"]
            blocks = state["blocks"]
            if abs(start - state["last"]) > 1e-5 or int(lmp.get_thermo("step")) != n:
                raise ValueError("Wrong restart")
            start = state["start"]
        while n < steps:
            if others(identity["gpu"]):
                print("External work detected, yielding GPU at block boundary")
                raise SystemExit(75)
            if time.time() > END - 150:
                raise SystemExit("Too little time to start another block")
            end = min(n + 100, steps)
            log = folder / f"thermo-{end}.log"
            lmp.command(f"log {log}")
            count = cb.rebuilds
            calls = cb.calls
            torch.cuda.synchronize()
            before = time.perf_counter()
            lmp.command(f"run {end - n} pre no post no")
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - before
            lmp.command("log none")
            if cb.error:
                raise cb.error
            if cb.calls - calls != end - n:
                raise ValueError("Callback count")
            values = trace(log, n, end)
            drift = 1000 * (values[:, -1] - start) / len(a)
            peak = float(abs(drift).max())
            blocks.append(
                {
                    "end": end,
                    "seconds": elapsed,
                    "peak": peak,
                    "last": float(drift[-1]),
                    "min_A": float(cb.closest),
                    "max_T": float(values[:, 0].max()),
                    "rebuilds": cb.rebuilds - count,
                    "thermo": sha256(log),
                    "residual": float(cb.engine.max_residual)
                    if hasattr(cb.engine, "max_residual")
                    else None,
                }
            )
            n = end
            restart = folder / f"restart-{end}"
            lmp.command(f"write_restart {restart}")
            state = {
                "start": start,
                "step": end,
                "restart": restart.name,
                "sha": sha256(restart),
                "last": float(values[-1, -1]),
                "blocks": blocks,
            }
            write(checkpoint, state, replace=True)
            if peak > 2 or cb.closest < 1.4:
                break
            if n % 500 == 0:
                print(
                    identity["arm"],
                    identity["size"],
                    n,
                    "steps",
                    elapsed * 10,
                    "ms/step",
                    peak,
                    flush=True,
                )
        cb.check()
        seconds = sum(b["seconds"] for b in blocks)
        maximum = max(b["peak"] for b in blocks)
        minimum = min(b["min_A"] for b in blocks)
        result = {
            "identity": identity,
            "steps": n,
            "peak_meV_atom": maximum,
            "min_A": minimum,
            "passed": maximum <= 2 and minimum >= 1.4 and n == steps,
            "seconds": seconds,
            "ms_step": seconds * 1000 / n,
            "ns_day": 0.0864 * n / seconds,
            "checks": cb.checks,
            "version": int(lmp.version()),
            "gpu_GiB": torch.cuda.max_memory_allocated() / 2**30,
            "blocks": blocks,
            "restart": state["sha"],
        }
        write(folder / "result.json", result)
        return result
    finally:
        lmp.close()


def run(gpu, tag, arm, sizes, steps):
    if arm not in ("hybrid", "mpa") or steps < 1:
        raise ValueError("Arm")
    f = read(OUT / "freeze.json")
    path = model_path(f["primary"])
    if sha256(path) != f["models"][f["primary"]]:
        raise ValueError("Changed primary")
    if arm == "hybrid":
        check = read(OUT / "gpucheck" / tag / "results.json")
        for key, h in (
            ("model", sha256(path)),
            ("engine", sha256(engine.__file__)),
            ("mesh_cuda", sha256(mesh_cuda.__file__)),
            ("local", sha256(local.__file__)),
        ):
            if check["identity"][key] != h:
                raise ValueError("Missing CUDA parity")
    with lease(gpu):
        for size in sizes:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            a = cells.initial(size)
            identity = {
                "arm": arm,
                "size": size,
                "gpu": gpu,
                "name": torch.cuda.get_device_name(),
                "code": sha256(__file__),
                "engine": sha256(engine.__file__),
                "geometry": sha256(cells.__file__),
                "model": sha256(path) if arm == "hybrid" else MPA_HASH,
                "steps": steps,
                "torch": str(torch.__version__),
                "freeze": sha256(OUT / "freeze.json"),
            }
            folder = OUT / "scaling" / tag / f"{steps}steps" / arm / str(size)
            calc = Teacher(a) if arm == "mpa" else engine.Hybrid(path, a, size)
            result = run_cell(folder, a, calc, identity, steps)
            print("Result", size, arm, result["ms_step"], result["passed"], flush=True)
            del calc
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run(
        int(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        list(map(int, sys.argv[5:])),
        int(sys.argv[4]),
    )
