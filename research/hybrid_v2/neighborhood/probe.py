"""Counterfactual response for each Mg-centered neighborhood, without label access."""

from multiprocessing import get_context

import numpy as np
import torch

from compact_mlff.physics import neighborhood as nb
from compact_mlff.study.storage import read, sha256, write

from ..routing.features import inputs, train
from ..routing.prepare import OUT as BASE

OUT = BASE.parent / "neighborhood-001"


def store(key, **arrays):
    p = OUT / (key + ".npz")
    if not p.exists():
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(p)
    write(OUT / (key + ".json"), {"hash": sha256(p)})


def fetch(key):
    p = OUT / (key + ".npz")
    if sha256(p) != read(OUT / (key + ".json"))["hash"]:
        raise ValueError("Changed neighborhood record")
    return np.load(p, allow_pickle=False)


def job(part):
    key = f"probe-{part}"
    if (OUT / (key + ".json")).exists():
        return
    records = []
    for a in data[part * 2 : part * 2 + 2]:
        g, model, f = inputs(a)
        centers, shell, domain = nb.shells(g)
        design = nb.descriptors(f, centers, shell)
        forces = []
        for w in shell:
            energy = nb.correction(model, w)
            force = -torch.autograd.grad(energy, g[0], retain_graph=True)[0]
            if not force.isfinite().all() or force.sum(0).norm() > 1e-7:
                raise ValueError("Invalid response")
            forces.append(force.numpy())
        records.append(
            (
                design.detach().numpy(),
                shell.detach().numpy(),
                domain.detach().numpy(),
                np.stack(forces),
            )
        )
    store(
        key,
        **{
            k: np.stack(v)
            for k, v in zip(
                ("x", "shell", "domain", "forces"),
                zip(*records, strict=True),
                strict=True,
            )
        },
    )


def run():
    global data
    data = train("mgcl2")
    protocol = read(BASE / "protocol.json", read(BASE / "ready.json")["protocol"])
    if protocol["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Invalid frame order")
    write(
        OUT / "protocol.json",
        {
            "source": sha256(__file__),
            "kernel": sha256(nb.__file__),
            "archive": sha256(BASE / "protocol.json"),
        },
    )
    with get_context("fork").Pool(16) as pool:
        for i, _ in enumerate(pool.imap_unordered(job, range(128))):
            if i % 10 == 0:
                print(i + 1, "/ 128", flush=True)
    arrays = {k: [] for k in ("x", "shell", "domain", "forces")}
    for part in range(128):
        with fetch(f"probe-{part}") as d:
            for k, values in arrays.items():
                values.append(d[k])
    store("probes", **{k: np.concatenate(v) for k, v in arrays.items()})
    print("Probe cache complete", flush=True)


if __name__ == "__main__":
    run()
