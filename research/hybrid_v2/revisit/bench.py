"""Compare cached and original solvers on neutral MgCl2 with fixed model weights."""

import sys
import time

import numpy as np
import torch
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from ..ms8.plan import atoms
from . import model
from .fit import MODES, OUT, plan


def compare(path, frames, device, loops=1):
    ref = model.ModularHybrid(path, device, shared=False)
    fast = model.ModularHybrid(path, device, shared=True)
    timing = np.zeros((loops, len(frames), 2))
    rng = np.random.default_rng(97)
    delta = []
    for n in range(loops):
        for index, a in enumerate(frames):
            obs = {}
            for j in rng.permutation(2):
                b = a.copy()
                b.info.clear()
                b.calc = (ref, fast)[j]
                if device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                e = b.get_potential_energy()
                f = b.get_forces()
                if device == "cuda":
                    torch.cuda.synchronize()
                timing[n, index, j] = 1000 * (time.perf_counter() - start)
                obs[j] = np.r_[e, f.ravel()]
            d = abs(obs[0] - obs[1])
            delta.append([float(d[0]), float(d[1:].max())])
            if d.max() > 1e-7:
                raise ValueError(delta[-1])
    med = np.median(timing[:, 2:], axis=(0, 1))
    return {
        "ms": timing.tolist(),
        "median": med.tolist(),
        "speedup": float(med[0] / med[1]),
        "delta": np.max(delta, 0).tolist(),
        "model": sha256(path),
    }


def run(gpu):
    rows = read(plan.OUT / "plan.json")["rows"]
    frames = [atoms(r) for r in [rows[0], rows[1], *rows]]
    while not (OUT / "results.json").exists():
        time.sleep(10)
    with lease(gpu):
        torch.cuda.set_device(0)
        results = {}
        for mode in MODES:
            path = OUT / f"model-{mode}.json"
            while not path.exists():
                time.sleep(5)
            results[mode] = compare(path, frames, "cuda", 2)
            print(mode, results[mode]["median"], results[mode]["delta"], flush=True)
        write(
            OUT / "timing.json",
            {
                "models": results,
                "gpu": gpu,
                "name": torch.cuda.get_device_name(),
                "code": sha256(__file__),
                "calculator": sha256(model.__file__),
                "solver": sha256(model.shared_ewald.__file__),
            },
        )


if __name__ == "__main__":
    run(int(sys.argv[1]))
