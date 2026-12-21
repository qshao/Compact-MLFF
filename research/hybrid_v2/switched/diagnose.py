"""Resolve the signed pair force into fitted, fixed and electrostatic terms."""

from multiprocessing import get_context

import torch
from ion_model import graph

from compact_mlff.study.storage import read, sha256, write

from ..adaptive.model import direct_models
from ..auto_physics import cores
from ..curve_data import train
from ..robust_checks import moved
from .cache import MG, OUT, kernel


def decompose(a, i, j, u, bundle):
    g = graph(a, MG)
    x = g[0].requires_grad_()
    model, extra = direct_models()
    fit = bundle["fit"]
    base = torch.cat([model.local(*g)[0], extra.local(*g)[0][42:]]) * x.new_tensor(
        fit["weights"]
    )
    core, _, terms, *_ = kernel.local(g, bundle["mode"])
    parts = {
        "radial": base[:42].sum(),
        "angular": base[42:].sum(),
        "original_core": cores(g, model, [fit["decay"]])
        @ x.new_tensor(fit["amplitudes"]),
        "like_guard": core,
        "refinement": terms @ x.new_tensor(bundle["extra"]),
    }
    result = {}
    for name, e in parts.items():
        f = -torch.autograd.grad(e, x, retain_graph=True)[0].numpy()
        result[name] = float((f[j] - f[i]) @ u / 2)
    return result


def job(record):
    parent = frames[record["parent"]]
    i, j = record["indices"]
    mode = record["mode"]
    fold = next(
        k
        for k, r in enumerate(results[mode]["folds"])
        if int(parent.info["group_id"]) in r["held"]
    )
    bundle = read(
        OUT / f"fold-{fold}-{mode}.json", results[mode]["folds"][fold]["model"]
    )
    out = []
    for row in record["rows"]:
        a, u = moved(parent, i, j, row["r"])
        f = decompose(a, i, j, u, bundle)
        f["electrostatic_remainder"] = row["force"] - sum(f.values())
        out.append({**f, "r": row["r"], "total": row["force"]})
    return {
        "parent": record["parent"],
        "pair": record["pair"],
        "mode": mode,
        "forces": out,
    }


if __name__ == "__main__":
    results = read(OUT / "results.json")["models"]
    frames = {a.info["config_id"]: a for a in train("mgcl2")}
    with get_context("fork").Pool(6) as pool:
        records = pool.map(job, read(OUT / "scan.json"))
    write(
        OUT / "terms.json",
        {
            "records": records,
            "code": sha256(__file__),
            "scan": sha256(OUT / "scan.json"),
        },
    )
