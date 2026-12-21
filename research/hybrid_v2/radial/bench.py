"""Test fixed-weight CUDA kernels and measure full ASE latency on 96 ions."""

import sys
import time

import numpy as np
import torch
from salt_common import lease

from compact_mlff.physics import repulsion_cuda
from compact_mlff.study.storage import read, sha256, write

from ..ms8.plan import atoms
from ..perturb.device import DeviceHybrid
from . import model
from .design import OUT, plan, radial


def micro(mode):
    gen = torch.Generator(device="cuda").manual_seed(53)
    values = []
    for n in (2048, 65536):

        def random(n=n):
            return torch.rand(n, dtype=torch.double, device="cuda", generator=gen)

        r, m, c = [
            v.requires_grad_() for v in (1.0 + random() * 2.2, random(), random())
        ]
        w = torch.arange(1, radial.WIDTH[mode] + 1, device="cuda", dtype=torch.double)

        def step(fused, r=r, m=m, c=c, w=w):
            e = (
                repulsion_cuda.fused_energy(r, m, c, w, len(w))
                if fused
                else radial.basis(r, m, c, mode) @ w
            )
            return (
                e,
                *torch.autograd.grad(
                    e, (r, m, c), allow_unused=True, materialize_grads=True
                ),
            )

        ref = step(False)
        actual = step(True)
        for a, b in zip(actual, ref, strict=True):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-12)
        stats = []
        for fused in (False, True):
            for _ in range(10):
                step(fused)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(100):
                step(fused)
            torch.cuda.synchronize()
            stats.append((time.perf_counter() - start) * 1e4)
        values.append(
            {
                "edges": n,
                "torch_us": stats[0],
                "triton_us": stats[1],
                "max_derivative_error": max(
                    float((a - b).abs().max())
                    for a, b in zip(actual[1:], ref[1:], strict=True)
                ),
            }
        )
    return values


def run(gpu):
    with lease(gpu):
        microbench = {m: micro(m) for m in ("pair", "environment")}
        print(microbench, flush=True)
    while not (OUT / "joint/results.json").exists():
        time.sleep(10)
    with lease(gpu):
        rows = read(plan.OUT / "plan.json")["rows"]
        models = {}
        for mode in radial.WIDTH:
            path = OUT / "joint" / f"model-{mode}.json"
            models[mode] = model.RadialHybrid(path, "cuda")
            models[mode + "-fused"] = model.RadialHybrid(path, "cuda", True)
        for mode in ("short", "dense"):
            models["prior-" + mode] = DeviceHybrid(
                plan.OUT / "response" / f"model-{mode}.json"
            )
        timing = {k: [] for k in models}
        rng = np.random.default_rng(188)
        delta = []
        for n, row in enumerate([*rows[-2:], *rows]):
            obs = {}
            for key in rng.permutation(list(models)):
                a = atoms(row)
                a.info.clear()
                a.calc = models[key]
                torch.cuda.synchronize()
                t = time.perf_counter()
                e = a.get_potential_energy()
                f = a.get_forces()
                torch.cuda.synchronize()
                ms = 1000 * (time.perf_counter() - t)
                obs[key] = np.r_[e, f.ravel()]
                if n >= 2:
                    timing[key].append(ms)
            for mode in radial.WIDTH:
                diff = abs(obs[mode] - obs[mode + "-fused"])
                delta.append([diff[0], diff[1:].max()])
                if diff.max() > 1e-8:
                    raise ValueError("CUDA disagreement")
        write(
            OUT / "timing.json",
            {
                "micro": microbench,
                "gpu": gpu,
                "name": torch.cuda.get_device_name(),
                "ms": timing,
                "median": {k: float(np.median(v)) for k, v in timing.items()},
                "delta": np.max(delta, 0).tolist(),
                "code": sha256(__file__),
                "model": sha256(model.__file__),
                "kernel": sha256(repulsion_cuda.__file__),
            },
        )


if __name__ == "__main__":
    run(int(sys.argv[1]))
