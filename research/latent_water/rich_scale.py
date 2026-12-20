"""End-to-end LAMMPS scaling and paired FP64 fixed-graph microbenchmark."""

import gc
import os
import time
from pathlib import Path

import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from accelerated import Engine
from common import ROOT
from lammps_water import session
from native_powers import NativePowers, parity
from rich_water import restore

REPEATS = [(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2), (4, 2, 2)]
BASE = Path("runs/rich-37123")
DEST = Path("runs/rich-scale")
BLOCKS = 20
SIZE = 100


def replay(engine):
    x = engine.x.clone()
    for _ in range(5):
        engine.step(x)
    samples = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(25):
            engine.step(x)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 40)
    return samples


def profile(folder, a, path, native):
    calc = restore(path, "cuda")
    if native:
        calc.model.powers = NativePowers().cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    with session(folder, "graph", 0.5, "cuda", calc, a) as (
        lmp,
        force,
        _initial,
        _topology,
    ):
        if native:
            force.calc = restore(path, "cuda")
            force.check()

        def advance(n):
            lmp.command(f"run {n} pre no post no")
            if force.error:
                raise force.error
            torch.cuda.synchronize()

        advance(10)
        start = lmp.get_thermo("etotal")
        count = force.rebuilds
        samples = []
        drift = []
        for _ in range(BLOCKS):
            t = time.perf_counter()
            advance(SIZE)
            samples.append(1000 * (time.perf_counter() - t) / SIZE)
            drift.append(1000 * (lmp.get_thermo("etotal") - start) / len(a))
        if not np.isfinite(drift).all():
            raise ValueError("Nonfinite energy")
        peak = torch.cuda.max_memory_allocated()
        force.check()
        engine = force.engine
        fast = replay(engine)
        plain = None
        if native:
            x = engine.x.clone()
            frame = (x, engine.cell, engine.z, engine.edges, None)
            ref = Engine(force.calc.model, frame, "native")
            ref.capture()
            torch.testing.assert_close(
                ref.step(x), engine.step(x), atol=1e-8, rtol=1e-9
            )
            plain = replay(ref)
        return {
            "model": sha256(path),
            "atoms": len(a),
            "step_ms": samples,
            "mean_ms": float(np.mean(samples)),
            "checks": force.checks,
            "rebuilds": force.rebuilds - count,
            "peak_bytes": peak,
            "delta_meV_atom": drift,
            "replay_ms": fast,
            "plain_replay_ms": plain,
            "capacity": force.capacity,
        }


def run():
    records = read(BASE / "complete.json")
    a = inputs(ROOT / "data/normalized/water_v1", 1, 1)[0]["valid"][0]
    write(
        DEST / "protocol.json",
        {
            "frame": a.info["config_id"],
            "device": torch.cuda.get_device_name(),
            "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
            "torch": str(torch.__version__),
            "steps": SIZE * BLOCKS,
            "hashes": {
                p: sha256(p)
                for p in [
                    "rich_scale.py",
                    "rich_water.py",
                    "lammps_water.py",
                    "accelerated.py",
                    "native.py",
                    "native_powers.py",
                    "powers.cu",
                    "powers.so",
                    "stencil.so",
                    "hybrid.py",
                ]
            },
            "records": records,
        },
    )
    errors = parity()
    print("CUDA angular parity", errors)
    if not (DEST / "parity.json").exists():
        write(DEST / "parity.json", {"errors": errors})
    receipts = {}
    for idx, reps in enumerate(REPEATS):
        for arm in ("control", "rich")[:: (-1) ** idx]:
            box = a.repeat(reps)
            name = f"{arm}-{len(box) // 3}"
            path = BASE / arm / "model.pt"
            if sha256(path) != records[f"{arm}/model.pt"]:
                raise ValueError("Checkpoint mismatch")
            out = DEST / name
            result = out / "result.json"
            if not result.exists():
                if out.exists():
                    out.rename(DEST / f"interrupted-{name}-{time.time_ns()}")
                gc.collect()
                torch.cuda.empty_cache()
                data = profile(out, box, path, arm == "rich")
                write(result, data)
                print(name, data["mean_ms"], data["checks"][-1], flush=True)
            receipts[name] = sha256(result)
    write(DEST / "complete.json", receipts)


if __name__ == "__main__":
    with (
        device(int(os.environ["CUDA_VISIBLE_DEVICES"])),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run()
