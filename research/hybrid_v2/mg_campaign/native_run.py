"""Alternate packers on one matched LAMMPS path, with equal ABBA block counts."""

import gc
import shutil
import sys
import time

import numpy as np
import torch
from lammps import lammps
from salt_common import lease, others

from compact_mlff.study.storage import read, sha256, write

from . import cells, coarse, engine, neighbor_adapter, scale
from .fit import model_path
from .plan import END, OUT


def compare(folder, src, a, calc, so, gpu):
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "input.data").exists():
        shutil.copyfile(src / "input.data", folder / "input.data")
    if sha256(folder / "input.data") != read(src / "identity.json")["input"]:
        raise ValueError("Changed input")
    checkpoint = folder / "state.json"
    state = read(checkpoint) if checkpoint.exists() else None
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        cb = scale.configure(lmp, folder, a, calc, state)
        python = cb.edges
        packer = neighbor_adapter.Packer(lmp, a, cb.capacity, so)

        def native(x, ids):
            return packer.edges("cuda")

        def parity():
            x = lmp.numpy.extract_atom("x")[: len(a)]
            ids = lmp.numpy.extract_atom("id")[: len(a)]
            for u, v in zip(python(x, ids), native(x, ids), strict=True):
                if not torch.equal(u, v):
                    raise ValueError("Wrong shifts or atom indices")

        parity()
        blocks = state["blocks"] if state else []
        start = state["start"] if state else float(lmp.get_thermo("etotal"))
        if int(lmp.get_thermo("step")) != 100 * len(blocks):
            raise ValueError("Restart mismatch")
        for b in range(len(blocks), 40):
            if time.time() > END - 60 or others(gpu):
                raise SystemExit(75)
            cpp = b % 4 in (1, 2)
            pack_time = []
            extract = native if cpp else python

            def timed_edges(x, ids, extract=extract, pack_time=pack_time):
                t = time.perf_counter()
                edges = extract(x, ids)
                pack_time.append(time.perf_counter() - t)
                return edges

            cb.edges = timed_edges
            end = (b + 1) * 100
            log = folder / f"thermo-{end}.log"
            lmp.command(f"log {log}")
            calls = cb.calls
            torch.cuda.synchronize()
            t = time.perf_counter()
            lmp.command("run 100 pre no post no")
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
            lmp.command("log none")
            if cb.error:
                raise cb.error
            if cb.calls != calls + 100:
                raise ValueError("Unexpected calls")
            data = scale.trace(log, end - 100, end)
            drift = 1000 * abs(data[:, -1] - start).max() / len(a)
            if drift > 2 or not pack_time or cb.closest < 1.4:
                raise ValueError("Failed trajectory")
            blocks.append(
                {
                    "native": cpp,
                    "end": end,
                    "seconds": elapsed,
                    "rebuilds": len(pack_time),
                    "packing_seconds": sum(pack_time),
                    "minimum": float(cb.closest),
                    "peak": float(drift),
                    "residual": float(cb.engine.max_residual),
                    "thermo": sha256(log),
                }
            )
            path = folder / f"restart-{end}"
            lmp.command(f"write_restart {path}")
            write(
                checkpoint,
                {
                    "start": start,
                    "restart": path.name,
                    "sha": sha256(path),
                    "blocks": blocks,
                },
                replace=True,
            )
        cb.check()
        metrics = {}
        for flag, name in enumerate(("python", "native")):
            selected = [row for row in blocks if row["native"] == bool(flag)]
            count = sum(b["rebuilds"] for b in selected)
            if len(selected) != 20:
                raise ValueError("Unbalanced comparison")
            metrics[name] = {
                "steps": 2000,
                "ms_step": sum(b["seconds"] for b in selected) / 2,
                "pack_ms_per_rebuild": 1000
                * sum(b["packing_seconds"] for b in selected)
                / count,
                "rebuilds": count,
            }
        gains = np.array([r["seconds"] for r in blocks]).reshape(-1, 4) @ np.array(
            [5, -5, -5, 5]
        )
        return {
            "metrics": metrics,
            "blocks": blocks,
            "speedup": metrics["python"]["ms_step"] / metrics["native"]["ms_step"],
            "faster_blocks": int((gains > 0).sum()),
            "paired_ms_saved": gains.tolist(),
            "checks": cb.checks,
            "input": sha256(folder / "input.data"),
        }
    finally:
        lmp.close()


def run(gpu, tag):
    f = read(OUT / "freeze.json")
    path = model_path(f["primary"])
    root = OUT / "native" / tag
    result = read(OUT / "coarse" / tag / "results.json")
    grid = result["selected"]
    so = neighbor_adapter.build()
    meta = read(root / "identity.json")
    if (
        not grid
        or sha256(path) != f["models"][f["primary"]]
        or sha256(so) != meta["binary"]
        or sha256(neighbor_adapter.__file__) != meta["adapter"]
    ):
        raise ValueError("Missing prerequisite")
    write(
        root / "benchmark.json",
        {
            "code": sha256(__file__),
            "gpu": gpu,
            "model": sha256(path),
            "grid": grid,
            "coarse": sha256(coarse.__file__),
            "packing": sha256(root / "identity.json"),
            "schedule": "ABBA x 10, 100 steps per block, A Python B C++",
        },
    )
    with lease(gpu):
        for size in list(cells.REPEATS)[1:]:
            target = root / str(size)
            if (target / "result.json").exists():
                continue
            if len(read(root / f"{size}.json")) != 20:
                raise ValueError("Missing packing test")
            src = OUT / "scaling" / tag / "2000steps/hybrid" / str(size)
            a = cells.initial(size)
            calc = engine.Hybrid(path, a, size)
            settings = result["sizes"][str(size)][grid]
            if not settings["passed"] or not read(src / "result.json")["passed"]:
                raise ValueError("Missing stability or agreement")
            calc.fast = coarse.Coarse(calc, int(grid), settings["iterations"])
            report = compare(target, src, a, calc, so, gpu)
            write(target / "result.json", report)
            print(size, report["metrics"], report["speedup"], flush=True)
            del calc
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
