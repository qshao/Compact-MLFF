"""Cache differentiable refinement branches for training each fold and budget."""

import time
from itertools import combinations_with_replacement
from multiprocessing import get_context

import numpy as np
import torch

from compact_mlff.physics import benefit
from compact_mlff.study.storage import read, sha256, write

from ..robust_checks import moved
from .features import BUDGETS, inputs, train
from .prepare import OUT, fetch, store


def evaluate(a, reg):
    g, model, f = inputs(a)
    scores = benefit.predict_gain(f, g[2], reg["reg"])
    rows = []
    active = []
    for b in BUDGETS:
        for w in reg["widths"]:
            de, gate = benefit.refine(
                model, scores, {"threshold": reg["thresholds"][str(b)], "width": w}
            )
            if not (gate > 0).any():
                force = torch.zeros_like(g[0])
            else:
                force = -torch.autograd.grad(de, g[0], retain_graph=True)[0]
            if force.sum(0).norm() > 1e-7 or not torch.isfinite(force).all():
                raise ValueError("Invalid routed force")
            rows.append(np.r_[de.item(), force.numpy().ravel()])
            active.append(int((gate > 0).sum()))
    return np.stack(rows, axis=1), np.array(active)


def geometries(data, parents):
    work = [(a, None) for a in data]
    for index in parents:
        a = data[index]
        d = a.get_all_distances(mic=True)
        z = a.numbers
        for s, t in combinations_with_replacement(np.unique(z), 2):
            mask = (z[:, None] == s) & (z[None, :] == t) & (d > 0)
            i, j = np.unravel_index(np.where(mask, d, np.inf).argmin(), d.shape)
            for r in (1.55, 1.70, 1.82):
                b, u = moved(a, i, j, r)
                work.append((b, (i, j, u)))
    return work


def job(task):
    outer, part = task
    key = f"branch-{outer}-{part}"
    if (OUT / (key + ".json")).exists():
        return key
    reg = read(OUT / f"reg-{outer}.json")
    results = []
    active = []
    for a, contact in work[part * 8 : (part + 1) * 8]:
        row, counts = evaluate(a, reg)
        if contact is not None:
            i, j, u = contact
            force = row[1:].reshape(len(a), 3, -1)
            row[0] = u @ (force[j] - force[i]) / 2
        results.append(row)
        active.append(counts)
    store(key, values=np.stack(results), active=np.stack(active))
    return key


def run():
    global work
    while not (OUT / "reg-4.json").is_file():
        time.sleep(10)
    data = train("mgcl2")
    protocol = read(OUT / "protocol.json")
    if [a.info["config_id"] for a in data] != protocol["ids"]:
        raise ValueError("Training archive mismatch")
    work = geometries(data, protocol["parents"])
    regs = [OUT / f"reg-{outer}.json" for outer in range(5)]
    if any(read(p)["kernel"] != sha256(benefit.__file__) for p in regs):
        raise ValueError("Changed router")
    parts = (len(work) + 7) // 8
    write(
        OUT / "branches.json",
        {
            "source": sha256(__file__),
            "models": [sha256(p) for p in regs],
            "parts": parts,
        },
    )
    tasks = [(outer, part) for part in range(parts) for outer in range(5)]
    with get_context("fork").Pool(15) as pool:
        for i, _ in enumerate(pool.imap_unordered(job, tasks)):
            if i % 20 == 0:
                print(i + 1, "/", len(tasks), flush=True)
    for k in range(5):
        arrays = []
        counts = []
        for p in range(parts):
            with fetch(f"branch-{k}-{p}") as d:
                arrays.append(d["values"])
                counts.append(d["active"])
        store(
            f"response-{k}",
            values=np.concatenate(arrays),
            active=np.concatenate(counts),
        )
    print("Finished", flush=True)


if __name__ == "__main__":
    run()
