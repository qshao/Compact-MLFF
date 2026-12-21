"""Cache label-free radial energy and force features in the previous frame order."""

from multiprocessing import get_context

import numpy as np
import torch
from ion_model import graph

from compact_mlff.physics import repulsion as radial
from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..ms8.plan import atoms
from ..perturb import plan
from ..routing.fit import geometries
from ..salts_v2 import MG

OUT = plan.OUT.parent / "radial-001"


def evaluate(a, probe):
    g = graph(a, MG)
    x = g[0].requires_grad_()
    features = radial.basis(*radial.edges(g), "environment")
    f = -torch.autograd.grad(
        features, x, torch.eye(len(features), dtype=x.dtype), is_grads_batched=True
    )[0]
    if not f.isfinite().all() or f.sum(1).norm() > 1e-8:
        raise ValueError("Force conservation")
    if probe is not None:
        i, j, u = probe
        return (f[:, j] - f[:, i]).numpy() @ u / 2
    return np.column_stack([features.detach().numpy(), f.flatten(1).numpy()]).T


def job(k):
    file = OUT / f"part-{k}.npz"
    meta = file.with_suffix(".json")
    if not meta.exists():
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, *[evaluate(*item) for item in work[k * 16 : k * 16 + 16]])
        tmp.replace(file)
        write(meta, {"hash": sha256(file)})
    if read(meta)["hash"] != sha256(file):
        raise ValueError("Changed feature cache")
    return sha256(file)


def load():
    record = read(OUT / "design.json")
    if record != identity():
        raise ValueError("Changed feature plan")
    values = []
    for k, h in enumerate(read(OUT / "complete.json")):
        path = OUT / f"part-{k}.npz"
        if sha256(path) != h:
            raise ValueError("Changed features")
        with np.load(path) as arr:
            values.extend(arr[key] for key in arr.files)
    if len(values) != 389:
        raise ValueError("Incomplete features")
    return np.stack(values[:256]), np.stack(values[256:373]), np.stack(values[373:])


def identity():
    return {
        "kernel": sha256(radial.__file__),
        "source": sha256(__file__),
        "protocol": sha256(plan.ROUTING / "protocol.json"),
        "corners": sha256(plan.OUT / "plan.json"),
    }


if __name__ == "__main__":
    data = train("mgcl2")
    p = read(plan.ROUTING / "protocol.json")
    if p["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Archive mismatch")
    work = geometries(data, p["parents"]) + [
        (atoms(row), None) for row in read(plan.OUT / "plan.json")["rows"]
    ]
    write(OUT / "design.json", identity())
    with get_context("fork").Pool(8) as pool:
        write(OUT / "complete.json", pool.map(job, range((len(work) + 15) // 16)))
