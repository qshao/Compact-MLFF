"""Compare the mesh and projected solve to the frozen reciprocal reference."""

import torch
from ion_model import graph
from polarization import Induction

from compact_mlff.physics import shared_ewald
from compact_mlff.study.storage import read, sha256, write

from ..revisit.model import ALPHA, MG, ex
from . import mesh
from .plan import OUT, atoms


def exact(g, damp):
    x, c, z, *_ = g
    alpha = x.new_tensor(ALPHA)[z]
    q = x.new_tensor(MG.charge)[z]
    ref = Induction(c, limit=10)
    base, formal = shared_ewald.ResponsePlan(
        c, q, z, alpha, ref.k, ref.weights, ref.self_field
    ).evaluate(x)
    induction, dq, mu, _ = ex.stationary(base, damp, damp * 0)
    return formal + induction, torch.cat([dq[:, None], mu], 1)


def measure(a, settings):
    g = graph(a, MG)
    x, c, z, i, j, s = g
    x.requires_grad_()
    r = (x[j] - x[i] + s @ c).norm(dim=1)
    overlap = x.new_zeros(len(x)).index_add(
        0, i, ex.cutoff(r, 2.05, 2.65) * (z[i] != z[j])
    )
    damp = 0.08 * overlap / (1 + overlap)
    alpha = x.new_tensor(ALPHA)[z]
    q = x.new_tensor(MG.charge)[z]
    e0, y0 = exact(g, damp)
    g0 = torch.autograd.grad(e0, x, retain_graph=True)[0]
    out = []
    for resolution, order, it in settings:
        calc = mesh.Mesh(c, z, q, alpha, (1, 1, 1), resolution, order)
        e, y, res = calc.energy(x, damp, it)
        grad = torch.autograd.grad(e, x, retain_graph=True)[0]
        error = (grad - g0).norm(dim=1)
        record = {
            "grid": resolution,
            "order": order,
            "iterations": it,
            "energy": float(abs(e.detach() - e0.detach())),
            "response": float(abs(y - y0).max()),
            "force": float(error.max()),
            "net": float(grad.sum(0).norm()),
            "residual": float(res),
        }
        print(record, flush=True)
        out.append(record)
    return out


def run():
    rows = read(OUT / "training.json")["rows"]
    settings = [
        (32, 8, 24),
        (32, 10, 24),
        (36, 10, 24),
        (40, 8, 24),
        (40, 10, 24),
        (48, 8, 24),
        (48, 10, 24),
        (48, 12, 24),
        (64, 10, 24),
    ]
    results = {r["id"]: measure(atoms(r), settings) for r in rows[:2]}
    write(
        OUT / "mesh-resolution.json",
        {"code": sha256(__file__), "solver": sha256(mesh.__file__), "errors": results},
    )


if __name__ == "__main__":
    run()
