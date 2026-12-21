"""Whole-model and padded-neighbor parity on the training geometries."""

from multiprocessing import get_context

import torch
from ion_model import graph

from compact_mlff.study.storage import read, sha256, write

from ..revisit.model import MG, ModularHybrid
from . import local, mesh
from .design import MODES
from .plan import OUT, PRIOR, atoms

RESOLUTION = 40
ORDER = 10


def job(task):
    mode, r = task
    a = atoms(r)
    a.info.clear()
    calc = ModularHybrid(PRIOR / f"model-{mode}.json")
    a.calc = calc
    e0 = a.get_potential_energy()
    f0 = a.get_forces()
    x, c, z, i, j, s = graph(a, MG, cutoff=6.3)
    x.requires_grad_()
    loc = local.Local(calc, z)
    m = mesh.Mesh(c, z, loc.q, calc.params[2][z], (1, 1, 1), RESOLUTION, ORDER)
    e, damp, _ = loc.evaluate(x, c, i, j, s)
    response, _, res = m.energy(x, damp, 24)
    total = e + response + len(a) * calc.fit["offset"]
    force = -torch.autograd.grad(total, x)[0]
    de = abs(float(total.detach()) - e0)
    df = float((force - torch.from_numpy(f0)).norm(dim=1).max())
    if de > 1e-5 or df > 2e-6 or res > 1e-9:
        raise ValueError((mode, de, df, res))
    return {
        "mode": mode,
        "id": r["id"],
        "energy": de,
        "force": df,
        "net": float(force.sum(0).norm()),
        "residual": float(res),
    }


if __name__ == "__main__":
    rows = read(OUT / "training.json")["rows"]
    with get_context("fork").Pool(8) as pool:
        records = pool.map(job, [(m, r) for m in MODES for r in rows])
    write(
        OUT / "cpu-parity.json",
        {
            "code": sha256(__file__),
            "local": sha256(local.__file__),
            "solver": sha256(mesh.__file__),
            "records": records,
        },
    )
    print(
        {k: max(r[k] for r in records) for k in ("force", "net", "energy", "residual")}
    )
