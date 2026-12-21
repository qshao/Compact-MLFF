"""Construct geometry-only features and train strictly nested routers."""

import time

import numpy as np
import torch
from ion_model import graph
from polarization import Induction

from compact_mlff.physics import benefit
from compact_mlff.physics.adaptive_response import AdaptiveResponse
from compact_mlff.study.storage import read, sha256, write

from ..adaptive.cache import ALPHA, MG, train
from .prepare import OUT, fetch, store

BUDGETS = (10, 20, 30)


def inputs(a, grad=True):
    g = graph(a, MG)
    x, c, z, *_ = g
    x.requires_grad_(grad)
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
    return g, model, benefit.features(model, g)


def target(split, outer):
    d = np.full((len(split), 96), np.nan)
    for inner in range(4):
        if inner == outer:
            continue
        held = [inner] if outer == 4 else sorted([outer, inner])
        key = "omit" + "".join(map(str, held))
        with fetch(key) as archive:
            idx = archive["indices"]
            if not np.array_equal(idx, np.flatnonzero(np.isin(split, held))):
                raise ValueError("Wrong excluded frames")
            active = split[idx] == inner
            e = archive["errors"][active, 1:].reshape(-1, 96, 3, 2)
            v = (e**2).sum(2)
            d[idx[active]] = v[:, :, 0] - v[:, :, 1]
    if not np.array_equal(np.isfinite(d).all(1), split != outer):
        raise ValueError("Incomplete nested predictions")
    return d


def run():
    data = train("mgcl2")
    z = np.stack([a.numbers == 17 for a in data]).astype(int)
    if not (OUT / "features.json").exists():
        f = np.stack([inputs(a, False)[2].numpy() for a in data])
        store("features", x=f, z=z)
    while not (OUT / "ready.json").exists():
        time.sleep(10)
    protocol = read(OUT / "protocol.json", read(OUT / "ready.json")["protocol"])
    if protocol["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Frames reordered")
    split = np.array(protocol["split"])
    with fetch("features") as archive:
        x = archive["x"]
    for outer in range(5):
        gain = target(split, outer)
        used = split != outer
        reg = benefit.train_benefit(x[used], z[used], gain[used])
        scores = benefit.predict_gain(
            torch.from_numpy(x), torch.from_numpy(z), reg
        ).numpy()
        thresholds = {str(b): benefit.calibrate(scores[used], b / 100) for b in BUDGETS}
        # Search narrow and broad transition widths relative to training-score dispersion.
        widths = [float(max(scores[used].std(), 1e-5) * k) for k in (1.0, 3.0)]
        write(
            OUT / f"reg-{outer}.json",
            {
                "outer": outer,
                "thresholds": thresholds,
                "widths": widths,
                "reg": reg,
                "kernel": sha256(benefit.__file__),
                "source": sha256(__file__),
                "training": np.flatnonzero(used).tolist(),
            },
        )
        print(outer, thresholds, widths, flush=True)


if __name__ == "__main__":
    run()
