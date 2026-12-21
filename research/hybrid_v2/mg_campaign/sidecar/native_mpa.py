"""Secondary check on the largest cell. Same ABBA packing schedule as the hybrid."""

import time

import numpy as np
import torch
from lammps import lammps
from salt_common import lease, others

from compact_mlff.study.storage import read, sha256, write

from .. import cells, mpa32, neighbor_adapter, scale
from ..plan import END, OUT

FOLDER = OUT / "native/v1/mpa32-1024"


def trajectory(a, so, lmp):
    src = OUT / "scaling/v1/2000steps/mpa32/1024"
    identity = read(src / "identity.json")
    initial = OUT / "scaling/v1/2000steps/mpa/1024/input.data"
    if (
        identity["input"] != sha256(initial)
        or identity["gpu"] != 1
        or identity["code"] != sha256(mpa32.__file__)
        or identity["engine"] != sha256(mpa32.engine.__file__)
    ):
        raise ValueError("Unmatched MACE protocol")
    write(
        FOLDER / "identity.json",
        {
            "code": sha256(__file__),
            "original": sha256(src / "identity.json"),
            "input": sha256(initial),
            "binary": sha256(so),
            "gpu": 1,
            "arm": "MACE-MPA-0 FP32",
        },
    )
    checkpoint = FOLDER / "state.json"
    state = read(checkpoint) if checkpoint.exists() else None
    if state:
        if sha256(FOLDER / state["restart"]) != state["sha"]:
            raise ValueError("Changed checkpoint")
        command = f"read_restart {FOLDER / state['restart']}"
    else:
        command = f"read_data {initial}"
    high = mpa32.Teacher(a)
    model = mpa32.Single(a)
    lmp.commands_string(f"""units metal
atom_style atomic
atom_modify sort 0 0.0
{command}
pair_style zero {model.cutoff} full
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
    cb = mpa32.Diagnostic(lmp, model, a, "cuda", "graph")
    cb.high = high
    cb.closest = np.inf
    lmp.set_fix_external_callback("network", cb)
    lmp.command("run 0")
    cb.check()
    python = cb.edges
    packer = neighbor_adapter.Packer(lmp, a, cb.capacity, so)
    x = lmp.numpy.extract_atom("x")[: len(a)]
    ids = lmp.numpy.extract_atom("id")[: len(a)]
    for u, v in zip(python(x, ids), packer.edges("cuda"), strict=True):
        if not torch.equal(u, v):
            raise ValueError("Different edges")
    start = state["start"] if state else float(lmp.get_thermo("etotal"))
    blocks = state["blocks"] if state else []
    if int(lmp.get_thermo("step")) != 100 * len(blocks):
        raise ValueError("Restart")
    for k in range(len(blocks), 40):
        if time.time() > END - 120 or others(1):
            raise SystemExit(75)
        cpp = k % 4 in (1, 2)
        times = []

        def extract(x, ids, cpp=cpp, times=times):
            begin = time.perf_counter()
            graph = packer.edges("cuda") if cpp else python(x, ids)
            times.append(time.perf_counter() - begin)
            return graph

        cb.edges = extract
        end = (k + 1) * 100
        log = FOLDER / f"thermo-{end}.log"
        lmp.command(f"log {log}")
        calls = cb.calls
        torch.cuda.synchronize()
        begin = time.perf_counter()
        lmp.command("run 100 pre no post no")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        lmp.command("log none")
        if cb.error:
            raise cb.error
        values = scale.trace(log, end - 100, end)
        peak = float(1000 * abs(values[:, -1] - start).max() / len(a))
        if peak > 2 or cb.calls != calls + 100 or cb.closest < 1.4 or not times:
            raise ValueError("Trajectory failure")
        blocks.append(
            {
                "native": cpp,
                "seconds": elapsed,
                "packing_seconds": sum(times),
                "rebuilds": len(times),
                "peak": peak,
                "end": end,
                "thermo": sha256(log),
                "minimum": float(cb.closest),
            }
        )
        restart = FOLDER / f"restart-{end}"
        lmp.command(f"write_restart {restart}")
        write(
            checkpoint,
            {
                "restart": restart.name,
                "sha": sha256(restart),
                "blocks": blocks,
                "start": start,
            },
            replace=True,
        )
        if end % 1000 == 0:
            print(end, peak, flush=True)
    cb.check()
    gains = np.array([r["seconds"] for r in blocks]).reshape(-1, 4) @ np.array(
        [5, -5, -5, 5]
    )
    metrics = {}
    for flag, label in enumerate(("python", "native")):
        rows = [r for r in blocks if r["native"] == bool(flag)]
        count = sum(b["rebuilds"] for b in rows)
        metrics[label] = {
            "ms_step": sum(b["seconds"] for b in rows) / 2,
            "steps": len(rows) * 100,
            "rebuilds": count,
            "pack_ms_per_rebuild": 1000
            * sum(r["packing_seconds"] for r in rows)
            / count,
        }
    write(
        FOLDER / "result.json",
        {
            "identity": read(FOLDER / "identity.json"),
            "blocks": blocks,
            "metrics": metrics,
            "faster_blocks": int((gains > 0).sum()),
            "checks": cb.checks,
            "paired_ms_saved": gains.tolist(),
        },
    )
    print(metrics)


if __name__ == "__main__":
    with lease(1):
        handle = lammps(cmdargs=["-log", "none", "-screen", "none"])
        try:
            trajectory(cells.initial(1024), neighbor_adapter.build(), handle)
        finally:
            handle.close()
