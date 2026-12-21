"""Checkpoint geometry Jacobians separately from any fitting."""

from multiprocessing import get_context

import numpy as np
import torch
from ion_model import graph
from polarization import Induction

from compact_mlff.physics import ionic_experts as ex
from compact_mlff.physics import ionic_response
from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..routing.fit import geometries
from ..routing.prepare import OUT as ROUTING
from ..salts_v2 import ALPHA, MG

OUT = ROUTING.parent / "experts-001"


def inputs(a):
    g = graph(a, MG)
    x, c, z, *_ = g
    x.requires_grad_()
    solver = Induction(c, limit=10)
    return g, ionic_response.Response(
        x,
        x.new_tensor(MG.charge)[z],
        z,
        x.new_tensor(ALPHA)[z],
        solver.k,
        solver.weights,
        solver.self_field,
    )


def evaluate(a):
    g, base = inputs(a)
    x, _, z, *_ = g
    damp, chi, rep, angles = ex.environments(g)
    energy = []
    checks = []
    for d, h in [(damp, chi * 0), (damp * 0, chi), (damp * 0, chi * 0), (damp, chi)]:
        e, q, m, res = ex.stationary(base, d, h)
        if any(q[z == k].sum().abs() > 1e-10 for k in (0, 1)):
            raise ValueError("Charge conservation")
        energy.append(e)
        checks.append([res, float(q.abs().max()), float(m.norm(dim=1).max())])
    cols = energy + list(rep) + list(angles)
    f = torch.stack([-torch.autograd.grad(v, x, retain_graph=True)[0] for v in cols])
    if f.sum(1).norm() > 1e-7 or not f.isfinite().all():
        raise ValueError("Force conservation")
    return np.column_stack(
        (torch.stack(cols).detach().numpy(), f.flatten(1).numpy())
    ).T, checks


def job(k):
    path = OUT / f"part-{k}.npz"
    meta = path.with_suffix(".json")
    if not meta.exists():
        vals = []
        stats = []
        for a, probe in work[k * 8 : k * 8 + 8]:
            v, checks = evaluate(a)
            if probe is not None:
                i, j, u = probe
                f = v[1:].reshape(len(a), 3, -1)
                v[0] = u @ (f[j] - f[i]) / 2
            vals.append(v)
            stats.append(checks)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, v=vals, checks=stats)
        tmp.replace(path)
        write(meta, {"hash": sha256(path)})
    if sha256(path) != read(meta)["hash"]:
        raise ValueError("Changed checkpoint")
    return k


def run():
    global work
    data = train("mgcl2")
    p = ROUTING / "protocol.json"
    protocol = read(p)
    if protocol["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Frame mismatch")
    work = geometries(data, protocol["parents"])
    parts = (len(work) + 7) // 8
    write(
        OUT / "plan.json",
        {
            "parts": parts,
            "protocol": sha256(p),
            "kernel": sha256(ex.__file__),
            "cache": sha256(__file__),
            "solver": sha256(ionic_response.__file__),
            "modes": list(ex.MODES),
        },
    )
    with get_context("fork").Pool(12) as pool:
        for i, _ in enumerate(pool.imap_unordered(job, range(parts))):
            if i % 10 == 0:
                print(i + 1, parts)
    write(OUT / "complete.json", [sha256(OUT / f"part-{k}.npz") for k in range(parts)])


if __name__ == "__main__":
    run()
