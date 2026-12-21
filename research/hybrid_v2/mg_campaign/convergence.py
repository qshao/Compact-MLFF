"""Select CG work by numerical residual alone on fixed, unlabelled supercells."""

from ion_model import graph

from compact_mlff.study.storage import read, sha256, write

from ..revisit.model import MG, ModularHybrid
from . import cells, local, mesh
from .parity import ORDER, RESOLUTION
from .plan import OUT, PRIOR


def run(size):
    file = OUT / "convergence" / f"{size}.json"
    if file.exists():
        return read(file)
    a = cells.initial(size)
    calc = ModularHybrid(PRIOR / "model-cl_margin.json")
    x, c, z, i, j, s = graph(a, MG, cutoff=6.3)
    loc = local.Local(calc, z)
    m = mesh.Mesh(
        c, z, loc.q, calc.params[2][z], cells.REPEATS[size], RESOLUTION, ORDER
    )
    _, damp, _ = loc.evaluate(x, c, i, j, s)
    stencil = m.stencil(x)
    import torch

    cost = torch.cat(
        [
            torch.full_like(damp[:, None], 8.0),
            (m.penalty + damp)[:, None].expand(-1, 3),
        ],
        1,
    )

    def field(y):
        return m.project(m.apply(stencil, y, m.kernel))

    y = torch.zeros_like(m.formal)
    r = -field(m.formal)
    inv = cost.reciprocal()
    direction = inv * r
    rz = (r * direction).sum()
    residuals = [float(r.abs().max())]
    for _ in range(80):
        image = field(direction) + cost * direction
        step = rz / (direction * image).sum().clamp_min(1e-60)
        y = y + step * direction
        r = r - step * image
        v = inv * r
        next_rz = (r * v).sum()
        direction = v + (next_rz / rz.clamp_min(1e-60)) * direction
        rz = next_rz
        residuals.append(float(r.abs().max()))
        if residuals[-1] < 1e-12:
            break
    residual = float((field(m.formal + y) + cost * y).abs().max())
    if residual > 1e-11:
        raise ValueError(residual)
    out = {
        "size": size,
        "residuals": residuals,
        "true": residual,
        "code": sha256(__file__),
        "mesh": sha256(mesh.__file__),
        "cells": sha256(cells.__file__),
        "order": ORDER,
        "grid": RESOLUTION,
        "steps": len(residuals) - 1,
    }
    write(file, out)
    print(size, out["steps"], residual, flush=True)
    return out


if __name__ == "__main__":
    for size in cells.REPEATS:
        run(size)
