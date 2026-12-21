"""Cache conservative adaptive corrections on training and contact geometries only."""

from dataclasses import asdict
from itertools import combinations_with_replacement

import numpy as np
import torch
from ion_model import graph
from polarization import Induction

from compact_mlff.physics import adaptive_response
from compact_mlff.physics.adaptive_response import AdaptiveResponse, Policy
from compact_mlff.study.storage import read, sha256, write

from ..ionic_response.cache import ALPHA, MG, ROOT, moved, train
from .oracle import SOURCE

OUT = SOURCE.parent / "adaptive-002"

POLICIES = {
    "light": Policy(0.03, 0.13),
    "sparse": Policy(0.03, 0.13),
    "medium": Policy(0.012, 0.12),
}


def build(a):
    x, c, z, *_ = graph(a, MG)
    x.requires_grad_()
    solver = Induction(c, limit=10)
    model = AdaptiveResponse(
        x,
        x.new_tensor(MG.charge)[z],
        z,
        x.new_tensor(ALPHA)[z],
        solver.k,
        solver.weights,
        solver.self_field,
    )
    return x, model


def calculate(a, verify=False):
    x, model = build(a)
    rows = []
    states = []
    for mode, policy in POLICIES.items():
        e, dq, _, g, res = model.solve(policy, uniform=0 if mode == "light" else None)
        f = -torch.autograd.grad(e, x, retain_graph=True)[0]
        if f.sum(0).norm() > 1e-8 or any(
            dq[model.groups == z].sum().abs() > 1e-10 for z in (0, 1)
        ):
            raise ValueError("Conservation failure")
        rows.append(np.r_[e.item(), f.numpy().ravel()])
        states.append(
            [
                int((g > 0).sum()),
                float(g.detach().sum()),
                float(dq.detach().abs().max()),
                res,
            ]
        )
    if verify:
        e = model.solve(POLICIES["sparse"], uniform=1)[0]
        f = -torch.autograd.grad(e, x)[0]
        key = a.info["config_id"] + ".json"
        old = read(SOURCE / "rows" / key, read(SOURCE / "complete.json")[key])["v"]
        j = read(SOURCE / "plan.json")["modes"].index("coupled8")
        np.testing.assert_allclose(
            np.r_[e.item(), f.numpy().ravel()], old[j], rtol=1e-8, atol=1e-8
        )
    return np.stack(rows), states


def contacts(a):
    d = a.get_all_distances(mic=True)
    z = a.numbers
    values = []
    for s, t in combinations_with_replacement(np.unique(z), 2):
        mask = (z[:, None] == s) & (z[None, :] == t) & (d > 0)
        i, j = np.unravel_index(np.where(mask, d, np.inf).argmin(), d.shape)
        for r in (1.55, 1.70, 1.82):
            b, u = moved(a, i, j, r)
            f = calculate(b)[0][:, 1:].reshape(len(POLICIES), -1, 3)
            values.append((f[:, j] - f[:, i]) @ u / 2)
    return np.stack(values)


def run():
    frames = train("mgcl2")
    write(
        OUT / "plan.json",
        {
            "code": sha256(__file__),
            "kernel": sha256(adaptive_response.__file__),
            "policies": {k: asdict(v) for k, v in POLICIES.items()},
            "order": list(POLICIES),
            "ids": [a.info["config_id"] for a in frames],
        },
    )
    hashes = {}
    for i, a in enumerate(frames):
        key = a.info["config_id"]
        path = OUT / "rows" / f"{key}.json"
        if not path.exists():
            values, states = calculate(a, verify=True)
            write(path, {"v": values.tolist(), "states": states})
        hashes[path.name] = sha256(path)
        group = int(a.info["group_id"])
        p = OUT / "rows" / f"probe-{group}.json"
        if not p.exists() and read(ROOT / "mgcl2" / "probes" / f"{group}.json")["id"] == key:
            write(p, {"id": key, "v": contacts(a).tolist()})
        if p.exists():
            hashes[p.name] = sha256(p)
        if i % 32 == 0:
            print("Prepared", i + 1, flush=True)
    if len(hashes) != 269:
        raise ValueError("Incomplete cache")
    write(OUT / "complete.json", hashes)
    print("Completed", len(hashes), flush=True)


if __name__ == "__main__":
    run()
