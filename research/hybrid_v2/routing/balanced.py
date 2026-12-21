"""Exploratory equal within-species activity control at the same 20% average budget."""

from multiprocessing import get_context

import numpy as np
import torch

from compact_mlff.physics import benefit
from compact_mlff.study.storage import read, sha256, write

from .features import inputs, train
from .fit import geometries
from .prepare import OUT, fetch, store


def adjust(reg, x, z, used):
    score = benefit.predict_gain(
        torch.from_numpy(x[used]), torch.from_numpy(z[used]), reg
    ).numpy()
    levels = [benefit.calibrate(score[z[used] == k], 0.2) for k in (0, 1)]
    return {**reg, "bias": (np.array(reg["bias"]) - levels).tolist()}, levels


def job(part):
    key = f"balance-{part}"
    if (OUT / (key + ".json")).exists():
        return
    rows = []
    flags = []
    for a, contact in work[part * 6 : (part + 1) * 6]:
        g, model, f = inputs(a)
        vals = []
        masks = []
        for config in settings:
            scores = benefit.predict_gain(f, g[2], config["reg"])
            masks.append((scores > 0).numpy())
            for w in config["widths"]:
                de, gate = benefit.refine(model, scores, {"threshold": 0.0, "width": w})
                force = (
                    -torch.autograd.grad(de, g[0], retain_graph=True)[0]
                    if (gate > 0).any()
                    else torch.zeros_like(g[0])
                )
                if force.sum(0).norm() > 1e-7 or not torch.isfinite(force).all():
                    raise ValueError("Invalid derivative")
                v = np.r_[de.item(), force.numpy().ravel()]
                if contact is not None:
                    i, j, u = contact
                    v[0] = u @ (force[j] - force[i]).numpy() / 2
                vals.append(v)
        rows.append(np.stack(vals, axis=1))
        flags.append(masks)
    store(key, v=np.array(rows), flags=np.array(flags))


def run():
    global settings, work
    protocol = read(OUT / "protocol.json")
    data = train("mgcl2")
    if protocol["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Archive changed")
    work = geometries(data, protocol["parents"])
    with fetch("features") as archive:
        x, z = archive["x"], archive["z"]
    settings = []
    for outer in range(5):
        used = np.array(protocol["split"]) != outer
        spec = read(OUT / f"reg-{outer}.json")
        if spec["training"] != np.flatnonzero(used).tolist():
            raise ValueError("Invalid calibration set")
        reg, levels = adjust(spec["reg"], x, z, used)
        settings.append({"reg": reg, "levels": levels, "widths": spec["widths"]})
    write(
        OUT / "balance-policy.json",
        {
            "settings": settings,
            "code": sha256(__file__),
            "kernel": sha256(benefit.__file__),
        },
    )
    parts = (len(work) + 5) // 6
    with get_context("fork").Pool(15) as pool:
        for i, _ in enumerate(pool.imap_unordered(job, range(parts))):
            if i % 10 == 0:
                print(i + 1, "/", parts, flush=True)
    values = []
    masks = []
    for i in range(parts):
        with fetch(f"balance-{i}") as a:
            values.append(a["v"])
            masks.append(a["flags"])
    store("balanced", values=np.concatenate(values), flags=np.concatenate(masks))
    print("Done", flush=True)


if __name__ == "__main__":
    run()
