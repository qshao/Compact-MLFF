"""Refit the existing Mg–Cl exponential amplitude jointly with the positive basis."""

from multiprocessing import get_context

import numpy as np
import torch
from ion_model import graph

from compact_mlff.study.storage import sha256, write

from ..adaptive.model import direct_models
from ..auto_physics import cores
from ..ms8.plan import atoms
from ..routing.fit import geometries
from ..salts_v2 import MG
from . import fit
from .design import OUT, radial


def exponential(item):
    a, probe = item
    g = graph(a, MG)
    x = g[0].requires_grad_()
    e = cores(g, direct_models()[0], [7.0])[1]
    f = -torch.autograd.grad(e, x)[0].numpy()
    if probe is None:
        return np.r_[e.item(), f.ravel()]
    i, j, u = probe
    return (f[j] - f[i]) @ u / 2


def run(task):
    kind, mode = task
    return fit.fit(mode, context, kind)


if __name__ == "__main__":
    write(
        OUT / "joint.json",
        {
            "source": sha256(__file__),
            "fit": sha256(fit.__file__),
            "control": sha256(
                OUT / "results.json"
                if (OUT / "results.json").exists()
                else OUT / "control" / "results.json"
            ),
            "floor": 0.05,
        },
    )
    raw = fit.score.design()
    batch = fit.previous.load_labels()
    data = raw[0][0]
    p = raw[0][6]
    if p["spec"]["decay"] != 7 or p["spec"]["amplitudes"][1] != 1:
        raise ValueError("Unexpected core")
    work = geometries(data, p["parents"]) + [(atoms(r), None) for r in batch[0]]
    with get_context("fork").Pool(8) as pool:
        cols = pool.map(exponential, work)
    exp = [np.stack(cols[:256]), np.stack(cols[256:373]), np.stack(cols[373:])]
    context = raw, batch, fit.load(), exp
    tasks = [(kind, mode) for kind in ("joint", "trim") for mode in radial.WIDTH]
    with get_context("fork").Pool(6) as pool:
        results = pool.map(run, tasks)
    for kind in ("joint", "trim"):
        write(
            OUT / kind / "results.json",
            {m: r for (k, m), r in zip(tasks, results, strict=True) if k == kind},
        )
