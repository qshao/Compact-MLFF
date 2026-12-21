"""MgCl2 paired response comparison with a common short-range basis."""

import sys
import time

import numpy as np
import torch
from ase.io import read as load

from ion_fit import data, metrics, regress, residual
from ion_model import Ionic, Species, graph
from polarization import Induction
from salt_common import read, sha256, write
from stages_qe import STUDY, snapshot
from transfer_data import paired

SPEC = Species(("Mg", "Cl"), (2.0, -1.0), (0.80, 1.45))
ROOT = STUDY / "mgcl2"
TARGET = ROOT / "response"
STEPS = {"field": 1, "three": 3, "mutual": 48}
ALPHA = (0.08, 2.0)


def correction(a, steps, limit=10):
    x, c, z, *_ = graph(a, SPEC)
    solver = Induction(c, limit=limit)
    q = x.new_tensor(SPEC.charge)[z]
    alpha = x.new_tensor(ALPHA)[z]
    x.requires_grad_()
    start = time.perf_counter()
    e, mu, r, n = solver(x, q, alpha, steps)
    f = -torch.autograd.grad(e, x)[0]
    seconds = time.perf_counter() - start
    if not torch.isfinite(f).all() or (steps == 48 and float(r) > 1e-9):
        raise ValueError("Unstable response")
    return np.r_[float(e.detach()), f.numpy().ravel()], {
        "seconds": seconds,
        "iterations": n,
        "residual": float(r),
        "max_mu_eA": float(mu.detach().norm(dim=1).max()),
    }


def pilot():
    a = snapshot("mgcl2", 9400, 12500)
    b, meta = paired(a, 940001)
    i = meta["site"]
    out = {}
    for name, n in STEPS.items():
        p, r = correction(a, n)
        hi, _ = correction(a, n, limit=12)
        shifted, _ = correction(b, n)
        out[name] = {
            **r,
            "max_component_change_limit12": float(abs(p - hi)[1:].max()),
            "central_delta_eV_A": (shifted - p)[1:].reshape(-1, 3)[i].tolist(),
        }
        if abs(p - hi)[1:].max() > 1e-4:
            raise ValueError("Reciprocal truncation")
    write(ROOT / "solver-pilot.json", {"pair": meta, "measurements": out}, replace=True)
    print(out)


def split(role, model):
    path = ROOT / role / "data.extxyz"
    if sha256(path) != read(path.with_name("dataset.json"))["file"]:
        raise ValueError("Modified split")
    frames = load(path, ":")
    seed = 9400 if role == "train" else 9500
    if len(frames) != (16 if role == "train" else 4):
        raise ValueError("Incomplete split")
    for i, a in enumerate(frames):
        if (
            a.info["role"] != role
            or int(a.info["group_id"]) != seed
            or a.info["variant"] != ("original", "outer")[i % 2]
        ):
            raise ValueError("Leakage or broken pairs")
        if i % 2:
            prev = frames[i - 1]
            center = a.info["site"]
            shell = prev.get_all_distances(mic=True)[center] <= 4
            if center != prev.info["site"] or not np.array_equal(
                a.positions[shell], prev.positions[shell]
            ):
                raise ValueError("Altered shell")
    X, y = data(frames, model, TARGET / "cache")
    targets = {"formal": y, "adaptive": y}
    logs = {}
    for k, n in STEPS.items():
        val, stats = zip(*(correction(a, n) for a in frames), strict=True)
        targets[k] = y - np.stack(val)
        logs[k] = stats
    return frames, X, targets, logs


def run():
    model = Ionic(SPEC)
    frames, X, Y, logs = split("train", model)
    n = len(frames[0])
    fits = {}
    for name, y in Y.items():
        arm = "adaptive" if name == "adaptive" else "formal"
        # Leave both members of a pair out together for hyperparameter selection.
        scores = {}
        for i in range(len(frames) // 2):
            test = np.arange(len(frames)) // 2 == i
            for key, p in regress(X[~test], y[~test], arm, model.width, n).items():
                d = residual(X[test], y[test], arm, key[1], p, n)
                scores.setdefault(key, []).append(
                    np.mean(d[:, 1:] ** 2) + 16 * np.mean((d[:, 0] / n) ** 2)
                )
        key = min(scores, key=lambda k: np.mean(scores[k]))
        w, b = regress(X, y, arm, model.width, n)[key]
        fits[name] = {
            "weights": w.tolist(),
            "offset": float(b),
            "arm": arm,
            "response": key[1],
            "ridge": key[0],
            "iterations": STEPS.get(name, 0),
        }
    write(
        TARGET / "freeze.json",
        {"fits": fits, "alpha": ALPHA, "dataset": sha256(ROOT / "train/dataset.json")},
    )
    valid, X, Y, stats = split("validation", model)
    out = {}
    for name, y in Y.items():
        fit = fits[name]
        m = metrics(valid, X, y, fit)
        d = residual(
            X,
            y,
            fit["arm"],
            fit["response"],
            (np.array(fit["weights"]), fit["offset"]),
            n,
        )[:, 1:].reshape(-1, n, 3)
        delta = np.stack(
            [
                v[a.info["site"]]
                for v, a in zip(d[1::2] - d[::2], valid[::2], strict=True)
            ]
        )
        m["pair_vector_rmse"] = float(np.sqrt(np.mean((delta**2).sum(1))))
        m["pair_errors"] = delta.tolist()
        out[name] = m
    write(TARGET / "validation.json", out)
    write(TARGET / "cost.json", {"training": logs, "validation": stats}, replace=True)
    print(out)


if __name__ == "__main__":
    if "pilot" in sys.argv:
        pilot()
    else:
        run()
