"""Paired, warmed force inference. Neighbor lists already on device."""

import sys
from pathlib import Path
from time import perf_counter

import torch
from compact_mlff.latent import graph
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from accelerated import Engine
from common import load


def run(n, repeats):
    calc, frames = load("cuda")
    m = calc.model
    g = graph(frames[0].repeat(repeats), m.config, "cuda")
    funcs = {"original": lambda: m.predict(g)[:2]}
    engines = {}
    torch.cuda.reset_peak_memory_stats()
    for mode in ["cached", "batch", "native", "replay"]:
        engine = Engine(m, g, "native" if mode == "replay" else mode)
        if mode == "replay":
            engine.capture()
        engines[mode] = engine
        funcs[mode] = lambda engine=engine: engine.step(g[0])[:2]
    ref, force = funcs["original"]()
    errors = {}
    for key, fn in funcs.items():
        for _ in range(2):
            e, f = fn()
        de = float(abs(ref.detach() - e.detach()))
        df = float((force - f).abs().max())
        if not (de < 1.0e-8 and df < 1.0e-8):
            raise ValueError((key, de, df))
        errors[key] = [de, df]
    times = {key: [] for key in funcs}
    for trial in range(6):
        for name in list(funcs)[:: 1 if trial % 2 == 0 else -1]:
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(3):
                funcs[name]()
            torch.cuda.synchronize()
            times[name].append(1000 * (perf_counter() - start) / 3)
    return dict(
        waters=n,
        edges=len(g[3][0]),
        shape=engines["batch"].mesh.shape,
        peak_bytes=torch.cuda.max_memory_allocated(),
        ms=times,
        errors=errors,
    )


if __name__ == "__main__":
    with device(0):
        for n, reps in [
            (64, (1, 1, 1)),
            (128, (2, 1, 1)),
            (256, (2, 2, 1)),
            (512, (2, 2, 2)),
            (1024, (4, 2, 2)),
            (2048, (4, 4, 2)),
            (4096, (4, 4, 4)),
        ]:
            out = Path("runs") / sys.argv[1] / f"{n}.json"
            if not out.exists():
                torch.cuda.empty_cache()
                write(out, run(n, reps))
            print(n, read(out)["errors"], flush=True)
