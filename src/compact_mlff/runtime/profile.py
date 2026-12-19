"""Isolate synchronous per-stage cost on changed coordinates."""

from time import perf_counter
import numpy as np


def breakdown(model, atoms, device="cpu", repeats=20):
    import torch
    from ..auto.neural import restore, geometry, edges, graph

    net = restore(model, device)
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    a = atoms.copy()
    samples = []
    rng = np.random.default_rng(70)
    for _ in range(3 + repeats):
        a.positions[:] = atoms.positions + rng.normal(0, 0.002, a.positions.shape)

        def mark():
            sync()
            return perf_counter()

        start = mark()
        edge = edges(a, net.cutoff + 0.5)
        t = mark()
        raw = geometry(a, net.prior, edge)
        u = mark()
        g = graph(raw, device, net.grid.dtype)
        v = mark()
        out = net(g)
        w = mark()
        [x.detach().cpu().numpy() for x in out if x is not None]
        samples.append(np.diff([start, t, u, v, w, mark()]) * 1000)
    return dict(
        zip(
            ["rebuild", "geometry", "graph", "energy_forces_stress", "return"],
            np.median(samples[3:], axis=0).tolist(),
            strict=True,
        )
    )
