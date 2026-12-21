"""Synchronized GPU energy and force timings on identical unlabeled inputs."""

import os
import sys
import time

import numpy as np
import torch
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from ..ms8.plan import atoms
from ..switched.model import SwitchedHybrid
from ..switched.score import MODES
from . import device
from .plan import OUT, ROOT


def benchmark(gpu):
    if (
        not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("GPU mapping")
    torch.cuda.set_device(0)
    rows = read(OUT / "plan.json")["rows"]
    fits = read(ROOT / "results.json")
    models = {}
    for m in MODES:
        path = ROOT / f"model-{m}.json"
        if sha256(path) != fits[m]["model"]:
            raise ValueError("Fit mismatch")
        models[m] = [SwitchedHybrid(path), device.DeviceHybrid(path)]
    timing = {k: [[], []] for k in models}
    parity = {k: [] for k in models}
    rng = np.random.default_rng(131)
    for k in [3, 6, 9, *range(len(rows))]:
        measure = len(timing[MODES[0]][0]) > 0
        for m in rng.permutation(MODES):
            predicted = []
            for slot, calc in enumerate(models[m]):
                a = atoms(rows[k])
                a.info.clear()
                a.calc = calc
                torch.cuda.synchronize()
                start = time.perf_counter()
                e = a.get_potential_energy()
                f = a.get_forces()
                torch.cuda.synchronize()
                ms = 1000 * (time.perf_counter() - start)
                timing[m][slot].append(ms)
                predicted.append((e, f, calc.gate))
            (e, f, g), (v, w, h) = predicted
            delta = [
                float(abs(e - v)),
                float(abs(f - w).max()),
                float(abs(g - h).max()),
            ]
            if not np.isfinite(delta).all() or max(delta) > 1e-7:
                raise ValueError(delta)
            parity[m].append(delta)
        if not measure:
            print("Warmup verified", flush=True)
    stats = {}
    for m, (cpu, cuda) in timing.items():
        c, g = np.median(cpu[3:]), np.median(cuda[3:])
        stats[m] = {
            "cpu_ms": cpu[3:],
            "gpu_ms": cuda[3:],
            "cpu_median": float(c),
            "gpu_median": float(g),
            "speedup": float(c / g),
            "max_difference": np.max(parity[m], axis=0).tolist(),
            "model": fits[m]["model"],
        }
        print(m, c, g, c / g)
    write(
        OUT / "benchmark.json",
        {
            "models": stats,
            "gpu": gpu,
            "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
            "name": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "plan": sha256(OUT / "plan.json"),
            "code": sha256(__file__),
            "runtime": sha256(device.__file__),
        },
    )


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    with lease(gpu):
        benchmark(gpu)
