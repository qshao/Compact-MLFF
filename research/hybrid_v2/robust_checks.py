"""Numerical and contact checks for scaled-core research candidates."""

import sys
from itertools import combinations_with_replacement

import numpy as np
import torch
from ion_model import graph

from compact_mlff.study.storage import read, sha256, write

from .curve_data import SPEC, models, train
from .curve_eval import energy
from .pilot import contacts, frames
from .robustness import ROOT, metrics
from .salts_v2 import batch


def potential(name, fit, g):
    scale = fit["core_scale"]
    if not 0 < scale <= 1:
        raise ValueError("Expected positive core scale at most one")
    key = "expanded_local" if name == "nacl" else "expanded_three"
    return energy(name, key, fit, g) + (scale - 1) * models(name)[0].local(*g)[1]


def predict(name, fit, a):
    g = graph(a, SPEC[name])
    x = g[0].requires_grad_()
    e = potential(name, fit, g)
    return e.item() + fit["offset"] * len(a), -torch.autograd.grad(e, x)[0].numpy()


def moved(a, i, j, r):
    u = a.get_distance(i, j, vector=True, mic=True)
    d = np.linalg.norm(u)
    u /= d
    b = a.copy()
    b.positions[i] += 0.5 * (d - r) * u
    b.positions[j] -= 0.5 * (d - r) * u
    np.testing.assert_allclose(b.get_distance(i, j, mic=True), r, atol=1e-8)
    return b, u


def probe(name, fit, a):
    d = a.get_all_distances(mic=True)
    z = a.numbers
    out = {}
    for s, t in combinations_with_replacement(np.unique(z), 2):
        mask = (z[:, None] == s) & (z[None, :] == t) & (d > 0)
        i, j = np.unravel_index(np.where(mask, d, np.inf).argmin(), d.shape)
        values = []
        for r in (1.92, 1.82, 1.7, 1.55):
            b, u = moved(a, i, j, r)
            _, f = predict(name, fit, b)
            values.append(float((f[j] - f[i]) @ u / 2))
        out[f"{s}-{t}"] = values
    return out


def derivative(name, fit, a):
    d = a.get_all_distances(mic=True)
    i, j = np.unravel_index(abs(d - 5.8).argmin(), d.shape)
    h = 1e-5
    b, u = moved(a, i, j, 5.8)
    _, f = predict(name, fit, b)
    plus, fp = predict(name, fit, moved(a, i, j, 5.8 + h)[0])
    minus, fm = predict(name, fit, moved(a, i, j, 5.8 - h)[0])
    cross = abs((plus - minus) / (2 * h) + (f[j] - f[i]) @ u / 2)
    g = graph(a, SPEC[name])
    x = g[0].requires_grad_()
    force = -torch.autograd.grad(potential(name, fit, g), x)[0]
    step = x.new_tensor(np.random.default_rng(717).normal(size=x.shape))
    step /= step.norm()
    p, m = [
        potential(name, fit, (x + sign * h * step, *g[1:])).item() for sign in (1, -1)
    ]
    return [
        float(abs((p - m) / (2 * h) + (force * step).sum().item())),
        float(cross),
        float(abs(fp - fm).max()),
    ]


def run(name, arm):
    p = ROOT / f"{name}.json"
    fit = read(p)["results"][arm]["fit"]
    valid = frames("validation") if name == "nacl" else batch(4, "validation")
    errors = []
    for a in valid:
        e, f = predict(name, fit, a)
        errors.append(np.r_[e - a.get_potential_energy(), (f - a.get_forces()).ravel()])
    out = {
        "source": sha256(p),
        "code": sha256(__file__),
        "dev": metrics(np.stack(errors)),
    }
    if name == "nacl":
        out["compression"] = []
        for a, i, j, u in contacts(valid, "validation"):
            _, f = predict(name, fit, a)
            out["compression"].append(
                [
                    a.info["config_id"],
                    float(np.linalg.norm(f - a.get_forces(), axis=1).max()),
                    float((f[j] - f[i]) @ u / 2),
                ]
            )
    else:
        diff = (np.array(errors)[1::2, 1:] - np.array(errors)[::2, 1:]).reshape(
            len(valid) // 2, -1, 3
        )
        out["response"] = float(
            np.mean(
                [
                    v[int(a.info["site"])] @ v[int(a.info["site"])]
                    for a, v in zip(valid[::2], diff, strict=True)
                ]
            )
            ** 0.5
        )
    starts = {}
    for a in train(name):
        if a.info["variant"] == "original":
            starts.setdefault(str(a.info["group_id"]), a)
    out["checks"] = {k: derivative(name, fit, a) for k, a in starts.items()}
    out["contacts"] = {k: probe(name, fit, a) for k, a in starts.items()}
    out["terminal_min"] = min(
        v[-1] for row in out["contacts"].values() for v in row.values()
    )
    out["max_checks"] = np.max(list(out["checks"].values()), axis=0).tolist()
    out["numerical_pass"] = (
        max(out["max_checks"][:2]) <= 1e-4 and out["terminal_min"] > 0
    )
    print(name, arm, out["dev"], out["max_checks"], out["terminal_min"], flush=True)
    write(ROOT / f"{name}-{arm}-checks.json", out)


if __name__ == "__main__":
    for arm in ("quarter", "tenth", "base"):
        run(sys.argv[1], arm)
