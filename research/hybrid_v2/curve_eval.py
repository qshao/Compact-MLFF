"""Evaluate immutable fits with energy gradients on development data."""

from multiprocessing import get_context

import numpy as np
import torch
from dataset import errors
from ion_model import graph
from polarization import Induction

from compact_mlff.study.storage import read, sha256, write

from .curve_data import DATA, HERE, OUT, SPEC, models, tag, train
from .curve_fit import WIDTHS
from .pilot import contacts, frames
from .salts_v2 import batch, induce


def energy(name, key, fit, g):
    x, c, z, i, j, _ = g
    primary, extra = models(name)
    basis, mode = key.split("_")
    w = x.new_tensor(fit["weights"])
    if len(w) != WIDTHS[basis] or mode not in ("local", "formal", "three", "direct"):
        raise ValueError("Incompatible model")
    f, core, _, r = primary.local(*g)
    e = core + f[: len(w)] @ w[:372]
    if basis == "expanded":
        e = e + extra.local(*g)[0][42:] @ w[372:]
    if mode != "local":
        e = e + primary.electro(x, c, z, i, j, r, primary.formal[z])
    if mode in ("direct", "three"):
        if name != "mgcl2":
            raise ValueError("Unsupported response")
        e = e + induce(Induction(c, limit=10), x, z, 3 if mode == "three" else 0)
    return e


def predict(name, key, fit, g):
    x = g[0].detach().requires_grad_()
    e = energy(name, key, fit, (x, *g[1:]))
    return e.item() + len(x) * fit["offset"], -torch.autograd.grad(e, x)[0].numpy()


def evaluate(job):
    name, key, fit, valid, probes = job
    de, df = [], []
    for a in valid:
        e, f = predict(name, key, fit, graph(a, SPEC[name]))
        de.append((e - a.get_potential_energy()) / len(a))
        df.append(f - a.get_forces())
    df = np.stack(df)
    z = np.array([a.get_chemical_symbols() for a in valid])
    m = {"energy_meV_atom": float(1000 * np.sqrt(np.mean(np.square(de)))), **errors(df)}
    m["species"] = {str(s): errors(df[z == s]) for s in np.unique(z)}
    m["static_pass"] = (
        m["energy_meV_atom"] <= 5
        and m["rmse"] <= 0.1
        and m["p95"] <= 0.35
        and m["max"] <= 0.8
    )
    m["frames"] = [
        {"id": a.info["config_id"], "energy_meV_atom": float(1000 * d), **errors(f)}
        for a, d, f in zip(valid, de, df, strict=True)
    ]
    if name == "mgcl2":
        delta = [
            v[a.info["site"]]
            for v, a in zip(df[1::2] - df[::2], valid[::2], strict=True)
        ]
        m["response"] = float(np.sqrt(np.mean(np.sum(np.square(delta), axis=1))))
    else:
        stress = []
        for a, i, j, u in probes:
            _, f = predict(name, key, fit, graph(a, SPEC[name]))
            ref = a.get_forces()
            stress.append(
                {
                    "id": a.info["config_id"],
                    "separation": float((f[j] - f[i]) @ u / 2),
                    "qe": float((ref[j] - ref[i]) @ u / 2),
                    **errors(f - ref),
                }
            )
        m["stress"] = stress
        m["stress_max"] = max(p["max"] for p in stress)
    return m


def verify(name, path):
    frozen = read(path)
    if (
        frozen["fit"] != sha256(HERE / "curve_fit.py")
        or frozen["design"] != tag(name)
        or frozen["labels"] != sha256(DATA / name / "train-256.extxyz")
        or frozen["protocol"] != sha256(HERE / "CURVE_PROTOCOL.md")
    ):
        raise ValueError("Study changed")
    data = train(name)
    if frozen["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Changed order")
    for r in frozen["runs"].values():
        if r["selected"] != min(r["fits"], key=lambda k: r["fits"][k]["cv_loss"]):
            raise ValueError("Changed selection")
        groups = {}
        for i, k in zip(r["indices"], r["folds"], strict=True):
            seed = data[i].info["group_id"]
            if groups.setdefault(seed, k) != k:
                raise ValueError("Split melt")
    return frozen


def run(folder=OUT):
    frozen = {s: verify(s, folder / f"{s}-freeze.json") for s in SPEC}
    result = {"source": sha256(__file__)}
    for name, record in frozen.items():
        valid = frames("validation") if name == "nacl" else batch(4, "validation")
        probes = list(contacts(valid, "validation")) if name == "nacl" else []
        jobs = {
            (k, key): (name, key, fit, valid, probes)
            for k, r in record["runs"].items()
            for key, fit in r["fits"].items()
        }
        rows = {}
        with get_context("fork").Pool(6) as pool:
            for (k, key), v in zip(
                jobs, pool.imap(evaluate, jobs.values()), strict=True
            ):
                rows.setdefault(k, {})[key] = v
        result[name] = {"freeze": sha256(folder / f"{name}-freeze.json"), "runs": rows}
        print(name, len(jobs), "evaluated", flush=True)
    write(OUT / "metrics.json", result)


if __name__ == "__main__":
    run()
