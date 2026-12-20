"""Check both native adjoints independently of the neural encoder."""

import torch
from compact_mlff.latent import graph
from compact_mlff.study.bundle import device

from accelerated import Engine
from common import load
from native import Assignment

with device(0):
    calc, frames = load("cuda")
    g = graph(frames[0], calc.model.config, "cuda")
    m = Engine(calc.model, g, "native").mesh
    torch.manual_seed(600)
    x = g[0].detach().requires_grad_()
    q = torch.randn((len(x), 3), device="cuda", dtype=torch.float64, requires_grad=True)
    m.interp.compute_weights(x)
    ref = m.interp.points_to_mesh(q)
    test = Assignment.apply(
        (m.ns * (x @ m.interp.inverse_cell)).contiguous(), q, m.interp, m.shape
    )
    seed = torch.randn_like(ref)
    dr = torch.autograd.grad(ref, (x, q), seed)
    dt = torch.autograd.grad(test, (x, q), seed)
    for name, a, b in zip(
        ("density", "position", "parameter"), (ref, *dr), (test, *dt)
    ):
        err = float((a.detach() - b.detach()).abs().max())
        print(name, err)
        if not err < 1.0e-10:
            raise ValueError(name)
