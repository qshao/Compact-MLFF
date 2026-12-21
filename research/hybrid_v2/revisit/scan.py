"""Reuse the common electrostatic force and differentiate local energy differences."""

from multiprocessing import get_context

import numpy as np
import torch
from ion_model import graph

from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..robust_checks import moved
from ..routing.fit import geometries
from .fit import MODES, OUT, plan, prior
from .model import MG, cores, direct_models, kernel, like, radial


def vector(b):
    # Transfer pair-only coefficients to all four corners of the environment basis.
    spline = np.asarray(b["radial"])
    if len(spline) == 3:
        spline = np.repeat(spline, 4)
    return np.r_[
        b["fit"]["weights"],
        b["fit"]["amplitudes"],
        spline,
        np.ravel(b["like"]),
        b["extra"] or np.zeros(32),
    ]


def derivative(a, i, j, u):
    g = graph(a, MG)
    x = g[0].requires_grad_()
    model, extra = direct_models()
    terms = torch.cat(
        [
            model.local(*g)[0],
            extra.local(*g)[0][42:],
            cores(g, model, [7.0]),
            radial.basis(*radial.edges(g), "environment"),
            like.features(g).flatten(),
            kernel.local(g, "dense")[2][9:],
        ]
    )
    # Reverse over reverse computes directional derivatives for all terms in one graph.
    v = torch.zeros_like(terms, requires_grad=True)
    f = -torch.autograd.grad(terms @ v, x, create_graph=True)[0]
    return torch.autograd.grad((f[j] - f[i]) @ x.new_tensor(u) / 2, v)[0].numpy()


def job(index):
    a = data[index]
    key = a.info["config_id"]
    path = OUT / f"scan-{index}.json"
    if path.exists():
        return read(path)
    fold = p["split"][index]
    weights = []
    for mode in MODES:
        info = results[mode]["folds"][fold]
        if int(a.info["group_id"]) not in info["held"]:
            raise ValueError("Leakage")
        weights.append(vector(read(OUT / f"fold-{fold}-{mode}.json", info["model"])))
    delta = np.asarray(weights) - weights[0]
    records = []
    for _, (i, j, u) in geometries([a], [0])[1::3]:
        pair = a[i].symbol + a[j].symbol
        base = np.asarray(reference[key, pair, "environment"])
        rows = np.stack(
            [
                derivative(moved(a, i, j, r)[0], i, j, u)
                for r in np.arange(145, 211, 5) / 100
            ]
        )
        values = base + delta @ rows.T
        for mode, forces in zip(MODES, values, strict=True):
            if mode == "angular_control":
                np.testing.assert_allclose(
                    forces, reference[key, pair, "dense"], atol=1e-6, rtol=0
                )
            records.append(
                {
                    "parent": key,
                    "mode": mode,
                    "pair": pair,
                    "forces": forces.tolist(),
                    "rise": float(np.diff(forces[:8]).max()),
                }
            )
    write(path, records)
    return records


if __name__ == "__main__":
    data = train("mgcl2")
    p = read(plan.ROUTING / "protocol.json")
    if p["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Wrong frame order")
    results = read(OUT / "results.json")
    src = prior.OUT / "joint/scan.json"
    reference = {(r["parent"], r["pair"], r["mode"]): r["forces"] for r in read(src)}
    write(
        OUT / "scan-plan.json",
        {
            "code": sha256(__file__),
            "reference": sha256(src),
            "results": sha256(OUT / "results.json"),
        },
    )
    with get_context("fork").Pool(13) as pool:
        records = pool.map(job, p["parents"])
    write(OUT / "scan.json", [v for group in records for v in group])
