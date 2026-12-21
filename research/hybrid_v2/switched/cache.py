"""Checkpoint geometry Jacobians separately from any fitting."""

from multiprocessing import get_context

import numpy as np
import torch
from ion_model import graph

from compact_mlff.physics import ionic_response
from compact_mlff.physics import switched as kernel
from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..routing.fit import geometries
from ..routing.prepare import OUT as ROUTING
from ..salts_v2 import MG

OUT = ROUTING.parent / "switched-001"


def evaluate(a):
    g = graph(a, MG)
    x = g[0].requires_grad_()
    core, _, features, short, gate = kernel.local(g, "adaptive")
    cols = torch.cat([core[None], features])
    force = torch.stack(
        [-torch.autograd.grad(v, x, retain_graph=True)[0] for v in cols]
    )
    if force.sum(1).norm() > 1e-7 or not force.isfinite().all():
        raise ValueError("Force conservation")
    return torch.cat([cols[:, None], force.flatten(1)], 1).detach().numpy().T, [
        float(short.double().mean()),
        float((gate > 0).double().mean()),
        float(gate.detach().mean()),
    ]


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
            "kernel": sha256(kernel.__file__),
            "cache": sha256(__file__),
            "solver": sha256(ionic_response.__file__),
            "prior": sha256(ROUTING.parent / "experts-001" / "results.json"),
        },
    )
    with get_context("fork").Pool(12) as pool:
        for i, _ in enumerate(pool.imap_unordered(job, range(parts))):
            if i % 10 == 0:
                print(i + 1, parts)
    write(OUT / "complete.json", [sha256(OUT / f"part-{k}.npz") for k in range(parts)])


if __name__ == "__main__":
    run()
