"""Fit energy and force columns using training-melt grouped cross-validation."""

from pathlib import Path

import numpy as np
import torch
from ase.io import read as read_atoms
from compact_mlff.data.split import sha256
from compact_mlff.study.storage import read, write
from scipy.linalg import solve

from dataset import errors
from ion_model import Ionic, graph
from salt_common import OUT

ARMS = ("local", "formal", "adaptive", "dispersion")
FOLDER = OUT / "ms2"
RIDGE = (1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0)
RESPONSES = (-0.15, -0.075, -0.025, 0.0, 0.025, 0.075, 0.15)


def design(model, g):
    x = g[0].detach().requires_grad_()
    col = model.columns(x, *g[1:])
    local = model.local(x, *g[1:])[0]
    # Batch the local feature Jacobian. Mesh assignments require separate adjoints.
    basis = torch.eye(model.width, dtype=x.dtype, device=x.device)
    grads = []
    for b in basis.split(12):
        grads.append(
            torch.autograd.grad(local, x, b, is_grads_batched=True, retain_graph=True)[
                0
            ]
        )
    for e in col[model.width :]:
        grads.append(torch.autograd.grad(e, x, retain_graph=True)[0].unsqueeze(0))
    return (
        torch.cat([col.detach()[None], -torch.cat(grads).flatten(1).T], 0).cpu().numpy()
    )


def cache_model(folder, model, a, key):
    path = folder / f"{key}.npz"
    from hashlib import sha256 as digest

    tag = digest(
        a.positions.tobytes()
        + a.numbers.tobytes()
        + a.cell.array.tobytes()
        + str(model.species).encode()
        + sha256(Path(__file__).with_name("ion_model.py")).encode()
        + sha256(__file__).encode()
    ).hexdigest()
    if not path.exists():
        g = graph(a, model.species, model.cutoff)
        matrix = design(model, g)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, tag=tag, X=matrix)
        tmp.replace(path)
    with np.load(path) as f:
        if str(f["tag"]) != tag:
            raise ValueError("Incompatible cache")
        return f["X"]


def data(frames, model, folder):
    X = np.stack([cache_model(folder, model, a, a.info["config_id"]) for a in frames])
    y = np.array(
        [np.r_[a.get_potential_energy(), a.get_forces().ravel()] for a in frames]
    )
    return X, y


def options(arm):
    return RESPONSES if arm in ("adaptive", "dispersion") else (0.0,)


def base(X, arm, t):
    y = X[:, :, -4].copy()
    if arm != "local":
        y += X[:, :, -3] + t * X[:, :, -2] + t * t * X[:, :, -1]
    return y


def regress(X, y, arm, width, n):
    # Normalize each column on the fit subset only. Intercept learned on energies.
    k = X.shape[-1] - 4 if arm == "dispersion" else width
    D = X[:, :, :k].copy()
    E = D[:, 0, :].mean(0)
    D[:, 0, :] -= E
    targets = np.stack([y - base(X, arm, t) for t in options(arm)], axis=2)
    avg = targets[:, 0, :].mean(0)
    targets[:, 0, :] -= avg
    weight = 4 * np.sqrt(3 * n) / n
    D[:, 0, :] *= weight
    targets[:, 0, :] *= weight
    A = D.reshape(-1, k)
    B = targets.reshape(len(A), -1)
    scale = np.sqrt((A**2).sum(0)).clip(min=0.01)
    A = A / scale
    gram = A.T @ A
    rhs = A.T @ B
    out = {}
    for reg in RIDGE:
        coeff = solve(gram + reg * np.eye(k), rhs, assume_a="pos") / scale[:, None]
        for idx, t in enumerate(options(arm)):
            w = coeff[:, idx]
            out[reg, t] = (w, (avg[idx] - E @ w) / n)
    return out


def residual(X, y, arm, t, p, n):
    w, offset = p
    d = base(X, arm, t) - y + X[:, :, : len(w)] @ w
    d[:, 0] += n * offset
    return d


def fit_arm(X, y, groups, arm, model):
    n = (X.shape[1] - 1) // 3
    records = {}
    if len(set(groups)) < 3:
        raise ValueError("Need independent melts")
    for g in sorted(set(groups)):
        test = groups == g
        fits = regress(X[~test], y[~test], arm, model.width, n)
        for key, p in fits.items():
            d = residual(X[test], y[test], arm, key[1], p, n)
            score = np.mean(d[:, 1:] ** 2) + 16 * np.mean((d[:, 0] / n) ** 2)
            records.setdefault(key, []).append(score)
    best = min(records, key=lambda k: np.mean(records[k]))
    w, b = regress(X, y, arm, model.width, n)[best]
    return {
        "arm": arm,
        "ridge": best[0],
        "response": best[1],
        "weights": w.tolist(),
        "offset": float(b),
        "cv_loss": float(np.mean(records[best])),
        "fold_loss": [float(x) for x in records[best]],
    }


def restore(rec, model=None):
    model = Ionic() if model is None else model
    model.mode = rec["arm"]
    model.response = rec["response"]
    model.offset = rec["offset"]
    w = torch.tensor(rec["weights"], dtype=torch.float64)
    model.coeff.copy_(w[: model.width])
    if model.mode == "dispersion":
        model.c6.copy_(w[model.width :])
    return model


def metrics(frames, X, y, rec):
    n = len(frames[0])
    d = residual(
        X, y, rec["arm"], rec["response"], (np.array(rec["weights"]), rec["offset"]), n
    )
    df = d[:, 1:].reshape(-1, n, 3)
    symbols = np.array([a.get_chemical_symbols() for a in frames])
    return {
        "energy_meV_atom": float(1000 * np.mean(d[:, 0] ** 2) ** 0.5 / n),
        "all": errors(df),
        "species": {str(s): errors(df[symbols == s]) for s in np.unique(symbols)},
    }


def run():
    manifest = read(OUT / "dataset.json")

    def load(role):
        path = OUT / f"{role}.extxyz"
        if sha256(path) != manifest["files"][path.name]:
            raise ValueError("Dataset changed")
        frames = read_atoms(path, ":")
        if any(a.info["role"] != role for a in frames):
            raise ValueError("Split mismatch")
        return frames

    train = load("train")
    model = Ionic()
    X, y = data(train, model, FOLDER / "cache")
    groups = np.array([a.info["group_id"] for a in train])
    if set(map(str, groups)) != {"7401", "7402", "7403"}:
        raise ValueError("Leakage")
    records = {}
    for arm in ARMS:
        fit = fit_arm(X, y, groups, arm, model)
        fit["train"] = metrics(train, X, y, fit)
        write(FOLDER / f"{arm}.json", fit)
        records[arm] = fit
    selected = min(records, key=lambda k: records[k]["cv_loss"])
    write(
        FOLDER / "selection.json",
        {"selected": selected, "dataset": sha256(OUT / "dataset.json")},
    )
    valid = load("validation")
    if any(str(a.info["group_id"]) != "7404" for a in valid):
        raise ValueError("Invalid development validation")
    Xv, yv = data(valid, model, FOLDER / "cache")
    results = {k: metrics(valid, Xv, yv, v) for k, v in records.items()}
    write(FOLDER / "validation.json", results)
    print(selected, results)


if __name__ == "__main__":
    run()
