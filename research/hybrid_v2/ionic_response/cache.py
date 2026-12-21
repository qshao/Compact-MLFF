"""Cache response energies and forces for training rows and signed contact constraints."""

from itertools import combinations_with_replacement

import numpy as np
import torch
from ion_model import graph
from polarization import Induction

from compact_mlff.physics import ionic_response
from compact_mlff.study.storage import read, sha256, write

from ..auto_physics import ROOT
from ..curve_data import train
from ..robust_checks import moved
from ..salts_v2 import ALPHA, MG

OUT = ROOT.parent / "ionic-response-001"
MODES = {
    "charge2": (2.0, False),
    "dipole": (None, True),
    "coupled2": (2.0, True),
    "coupled8": (8.0, True),
}


def calculate(a):
    x, c, z, *_ = graph(a, MG)
    x.requires_grad_()
    solver = Induction(c, limit=10)
    q = x.new_tensor(MG.charge)[z]
    alpha = x.new_tensor(ALPHA)[z]
    model = ionic_response.Response(
        x, q, z, alpha, solver.k, solver.weights, solver.self_field
    )
    values = []
    checks = []
    for h, d in MODES.values():
        energy, dq, mu, res = model.solve(hardness=h, dipoles=d)
        f = -torch.autograd.grad(energy, x, retain_graph=True)[0]
        if f.sum(0).norm() > 1e-8 or any(
            dq[z == i].sum().abs() > 1e-10 for i in (0, 1)
        ):
            raise ValueError("Conservation failure")
        values.append(np.r_[energy.item(), f.numpy().ravel()])
        checks.append(
            [
                float(dq.abs().max()),
                float(mu.norm(dim=1).max()),
                res,
                float(f.sum(0).norm()),
            ]
        )
    return np.stack(values), np.array(checks)


def contacts(a):
    d = a.get_all_distances(mic=True)
    z = a.numbers
    values = []
    for s, t in combinations_with_replacement(np.unique(z), 2):
        mask = (z[:, None] == s) & (z[None, :] == t) & (d > 0)
        i, j = np.unravel_index(np.where(mask, d, np.inf).argmin(), d.shape)
        for r in (1.55, 1.70, 1.82):
            b, u = moved(a, i, j, r)
            f = calculate(b)[0][:, 1:].reshape(len(MODES), -1, 3)
            values.append((f[:, j] - f[:, i]) @ u / 2)
    return np.stack(values)


def run():
    data = train("mgcl2")
    write(
        OUT / "plan.json",
        {
            "source": sha256(__file__),
            "model": sha256(ionic_response.__file__),
            "modes": list(MODES),
            "frames": [a.info["config_id"] for a in data],
            "alpha": ALPHA,
        },
    )
    probes = ROOT / "mgcl2" / "probes"
    hashes = {}
    for i, a in enumerate(data):
        key = a.info["config_id"]
        path = OUT / "rows" / f"{key}.json"
        if not path.exists():
            v, c = calculate(a)
            write(path, {"v": v.tolist(), "check": c.tolist()})
        hashes[path.name] = sha256(path)
        group = int(a.info["group_id"])
        p = OUT / "rows" / f"probe-{group}.json"
        if not p.exists() and read(probes / f"{group}.json")["id"] == key:
            write(p, {"id": key, "v": contacts(a).tolist()})
        if p.exists():
            hashes[p.name] = sha256(p)
        if i % 32 == 0:
            print("Prepared", i + 1, flush=True)
    if len(hashes) != 269:
        raise ValueError("Missing records")
    write(OUT / "complete.json", hashes)
    print("Completed", len(hashes), flush=True)


if __name__ == "__main__":
    run()
