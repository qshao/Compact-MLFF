"""Nested regression of signed neighborhood benefit and activation calibration."""

import time
from multiprocessing import get_context

import numpy as np
import torch

from compact_mlff.physics import neighborhood as nb
from compact_mlff.study.storage import read, sha256, write

from ..routing.features import BUDGETS, inputs, train
from ..routing.fit import geometries
from ..routing.prepare import fetch as original
from .probe import BASE, OUT, fetch, store


def gain(error, delta, domain, shell):
    """Drop in local squared vector loss divided by the number of refined ions."""
    if (
        error.shape != (len(delta), delta.shape[2], 3)
        or delta.shape[:-1] != domain.shape
        or shell.shape != domain.shape
    ):
        raise ValueError("Incompatible probe dimensions")
    count = (shell > 0).sum(2)
    if not count.all():
        raise ValueError("Empty neighborhood")
    change = -np.sum(delta * (2 * error[:, None] + delta), axis=-1)
    return (domain * change).sum(2) / count


def light_error(split, outer):
    e = np.full((len(split), 96, 3), np.nan)
    for inner in range(4):
        if outer == inner:
            continue
        held = [inner] if outer == 4 else sorted([inner, outer])
        with original("omit" + "".join(map(str, held))) as archive:
            indices = archive["indices"]
            if not np.array_equal(indices, np.flatnonzero(np.isin(split, held))):
                raise ValueError("Incorrectly excluded groups")
            use = split[indices] == inner
            e[indices[use]] = archive["errors"][use, 1:, 0].reshape(-1, 96, 3)
    if not np.array_equal(np.isfinite(e).all((1, 2)), split != outer):
        raise ValueError("Missing predictions")
    return e


def regression(x, y):
    a = x.reshape(-1, x.shape[-1])
    center = a.mean(0)
    scale = a.std(0).clip(min=0.01)
    t = (a - center) / scale
    b = y.flatten().clip(-0.05, 0.05)
    coef = (
        np.linalg.solve(
            t.T @ t + 0.05 * len(t) * np.eye(t.shape[1]), t.T @ (b - b.mean())
        )
        / scale
    )
    return {"coef": coef.tolist(), "bias": float(b.mean() - center @ coef)}


def calibrate(scores, shell, budget):
    # A site is active if any covering center passes the threshold.
    maxima = np.where(shell > 0, scores[:, :, None], -np.inf).max(1).ravel()
    if not 0 < budget < 100 or np.isfinite(maxima).mean() <= budget / 100:
        raise ValueError("Infeasible activation budget")
    return float(np.quantile(maxima, 1 - budget / 100, method="higher"))


def trainers(split):
    with fetch("probes") as archive:
        x, shell, domain, d = (archive[k] for k in ("x", "shell", "domain", "forces"))
    regs = []
    for outer in range(5):
        use = split != outer
        error = light_error(split, outer)
        target = gain(error[use], d[use], domain[use], shell[use])
        reg = regression(x[use], target)
        s = nb.center_scores(torch.from_numpy(x[use]), reg).numpy()
        thresholds = {str(b): calibrate(s, shell[use], b) for b in BUDGETS}
        widths = [float(max(s.std(), 1.0e-6) * w) for w in (1.0, 3.0)]
        regs.append(
            {
                "outer": outer,
                "train": np.flatnonzero(use).tolist(),
                "reg": reg,
                "thresholds": thresholds,
                "widths": widths,
            }
        )
        print(outer, thresholds, widths, flush=True)
    return regs


def evaluate(a, config):
    g, model, f = inputs(a)
    centers, shell, _ = nb.shells(g)
    score = nb.center_scores(nb.descriptors(f, centers, shell), config["reg"])
    rows = []
    gates = []
    for b in BUDGETS:
        for w in config["widths"]:
            gate = nb.shared_gate(
                shell, score, {"threshold": config["thresholds"][str(b)], "width": w}
            )
            de = nb.correction(model, gate)
            force = (
                -torch.autograd.grad(de, g[0], retain_graph=True)[0]
                if (gate > 0).any()
                else torch.zeros_like(g[0])
            )
            if force.sum(0).norm() > 1e-7 or not force.isfinite().all():
                raise ValueError("Nonconservative branch")
            rows.append(np.r_[de.item(), force.numpy().ravel()])
            gates.append(gate.detach().numpy())
    return np.stack(rows, axis=1), np.stack(gates)


def job(item):
    outer, part = item
    key = f"branch-{outer}-{part}"
    if (OUT / (key + ".json")).exists():
        return
    rows = []
    gates = []
    for a, probe in work[part * 8 : (part + 1) * 8]:
        v, g = evaluate(a, settings[outer])
        if probe is not None:
            i, j, u = probe
            f = v[1:].reshape(len(a), 3, -1)
            v[0] = u @ (f[j] - f[i]) / 2
        rows.append(v)
        gates.append(g)
    store(key, v=np.stack(rows), gates=np.stack(gates))


def run():
    global work, settings
    while not (OUT / "probes.json").is_file():
        time.sleep(10)
    protocol = read(BASE / "protocol.json", read(OUT / "protocol.json")["archive"])
    data = train("mgcl2")
    if (
        protocol["ids"] != [a.info["config_id"] for a in data]
        or sha256(nb.__file__) != read(OUT / "protocol.json")["kernel"]
    ):
        raise ValueError("Changed archive or kernel")
    settings = trainers(np.asarray(protocol["split"]))
    write(OUT / "routers.json", {"settings": settings, "source": sha256(__file__)})
    work = geometries(data, protocol["parents"])
    parts = (len(work) + 7) // 8
    jobs = [(o, p) for p in range(parts) for o in range(5)]
    with get_context("fork").Pool(15) as pool:
        for i, _ in enumerate(pool.imap_unordered(job, jobs)):
            if i % 20 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    for o in range(5):
        v, g = [], []
        for p in range(parts):
            with fetch(f"branch-{o}-{p}") as d:
                v.append(d["v"])
                g.append(d["gates"])
        store(f"response-{o}", v=np.concatenate(v), gates=np.concatenate(g))
    print("Done", flush=True)


if __name__ == "__main__":
    run()
