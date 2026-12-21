"""Matched small-cell NVT continuations. No label access."""

import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ase.io.lammpsdata import write_lammps_data
from lammps import lammps
from salt_common import MPA_HASH, lease, others
from salt_md import Teacher

from compact_mlff.study.storage import read, sha256, write

from . import engine, sample
from .fit import model_path
from .plan import END, OUT, SEEDS

BASE = OUT / "liquid"


def source(seed):
    sample.setup()
    receipt = read(sample.MD / f"{seed}.json")
    folder = sample.liquid.TRIAL / "mgcl2" / str(seed)
    _, a, seq, files = sample.liquid.trajectory("mgcl2", seed)
    screen = read(folder / "screen.json", receipt["screen"])
    state = read(folder / "state.json")
    if (
        not screen["passed"]
        or screen["source"] != files
        or state["step"] != 20000
        or state["x"] != seq[-1]["x"]
    ):
        raise ValueError("Invalid terminal state")
    a.positions[:] = state["x"]
    a.wrap()
    a.set_momenta(state["p"])
    path = BASE / f"input-{seed}.data"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as fp:
            write_lammps_data(fp, a, masses=True, velocities=True)
        tmp.replace(path)
    write(
        BASE / f"input-{seed}.json",
        {
            "state": sha256(folder / "state.json"),
            "screen": receipt["screen"],
            "data": sha256(path),
        },
    )
    return a, path


def summarize(a, rows):
    blocks = [sample.liquid.block(a, rows[n : n + 100]) for n in (40, 140)]
    ok = all(
        abs(b["T_K"] / 1150 - 1) < 0.15
        and b["exchange"] > 0.35
        and b["order"] < 0.4
        and min(b["msd_A2"].values()) > 2
        for b in blocks
    )
    return blocks, ok


def integrate(gpu, arm, seed, calc, a, path):
    folder = BASE / arm / str(seed)
    state_file = folder / "state.json"
    state = read(state_file) if state_file.exists() else None
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        if state:
            if sha256(folder / state["file"]) != state["restart"]:
                raise ValueError("Restart changed")
            cmd = f"read_restart {folder / state['file']}"
            rows = state["rows"]
        else:
            cmd = f"read_data {path}"
            rows = []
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
fix thermal all nvt temp 1150 1150 0.1
timestep 0.001
thermo_style custom step temp pe ke etotal
thermo 50
""")
        cb = engine.Matched(lmp, calc, a, "cuda", "graph")
        cb.closest = state["minimum"] if state else np.inf
        lmp.set_fix_external_callback("network", cb)
        lmp.command("run 0")
        cb.check()
        if int(lmp.get_thermo("step")) != 50 * len(rows):
            raise ValueError("Wrong step")
        while len(rows) < 240:
            if len(rows) % 10 == 0 and (others(gpu) or time.time() > END - 100):
                raise SystemExit(75)
            n = cb.calls
            lmp.command("run 50 pre no post no")
            if cb.error:
                raise cb.error
            if cb.calls != n + 50:
                raise ValueError("Invalid callback count")
            temp = float(lmp.get_thermo("temp"))
            x = lmp.numpy.extract_atom("x")[: len(a)].copy()
            previous = np.array(rows[-1]["x"]) if rows else a.positions
            length = a.cell[0, 0]
            x -= length * np.rint((x - previous) / length)
            if np.abs(x - previous).max() > 0.45 * length or not 300 < temp < 3000:
                raise ValueError("Ambiguous unwrap or temperature excursion")
            step = int(lmp.get_thermo("step"))
            rows.append(
                {
                    "x": x.tolist(),
                    "T": temp,
                    "step": step,
                    "energy": float(lmp.get_thermo("pe")),
                }
            )
            if step % 500 == 0:
                restart = folder / f"restart-{step}"
                lmp.command(f"write_restart {restart}")
                write(
                    state_file,
                    {
                        "file": restart.name,
                        "restart": sha256(restart),
                        "rows": rows,
                        "minimum": cb.closest,
                    },
                    replace=True,
                )
                if step % 2000 == 0:
                    print(arm, seed, step, temp, cb.closest, flush=True)
        cb.check()
        blocks, passed = summarize(a, rows)
        return {
            "seed": seed,
            "arm": arm,
            "input": sha256(path),
            "steps": rows[-1]["step"],
            "blocks": blocks,
            "minimum": cb.closest,
            "passed": passed and cb.closest >= 1.4,
            "checks": cb.checks,
            "state": sha256(state_file),
        }
    finally:
        lmp.close()


def run(gpu, arms):
    frozen = read(OUT / "freeze.json")
    path = model_path(frozen["primary"])
    if (
        sha256(path) != frozen["models"][frozen["primary"]]
        or not read(OUT / "nve.json")["passed"]
    ):
        raise ValueError("Missing prerequisites")
    write(
        BASE / "protocol.json",
        {
            "code": sha256(__file__),
            "description": sha256(Path(__file__).with_name("LIQUID.md")),
            "gpu": gpu,
            "seeds": SEEDS,
            "primary": sha256(path),
            "teacher": MPA_HASH,
            "engine": sha256(engine.__file__),
        },
    )
    with lease(gpu):
        for arm in arms:
            if arm not in ("hybrid", "mpa"):
                raise ValueError(arm)
            for seed in SEEDS:
                result = BASE / arm / str(seed) / "result.json"
                if result.exists():
                    continue
                a, source_file = source(seed)
                result.parent.mkdir(parents=True, exist_ok=True)
                calc = Teacher(a) if arm == "mpa" else engine.Hybrid(path, a, 32)
                report = integrate(gpu, arm, seed, calc, a, source_file)
                write(result, report)
                print(arm, seed, "passed", report["passed"], flush=True)
                del calc
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2:])
