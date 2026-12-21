"""Fixed-ridge pooled and within-composition controls for LiCl–KCl."""

import functools
import operator
from pathlib import Path

import numpy as np
from ase.io import read as load
from scipy.linalg import solve

from dataset import errors
from ion_fit import base, data
from ion_model import Ionic, Species
from salt_common import read, sha256, write
from transfer_data import INDEX, MIX, STUDY

SPEC = Species(("Li", "K", "Cl"), (1.0, 1.0, -1.0), (0.72, 1.23, 1.45))
DEST = STUDY / "ms3"
RIDGE = 0.01


def fraction(frames):
    return np.array([(a.numbers == 3).sum() / (a.numbers != 17).sum() for a in frames])


def regression(X, y, x, width, ridge=RIDGE):
    # Eliminate the composition-specific energy origins analytically. The two
    # endmember origins are identifiable only for multi-composition training.
    n = (y.shape[1] - 1) // 3
    A = X[:, :, :width].copy()
    B = y - base(X, "formal", 0.0)
    pooled = len(set(x)) > 1
    C = np.stack([1 - x, x], axis=1) if pooled else np.ones((len(x), 1))
    origins = np.linalg.lstsq(C, np.c_[A[:, 0], B[:, 0]], rcond=None)[0]
    A[:, 0] -= C @ origins[:, :-1]
    B[:, 0] -= C @ origins[:, -1]
    weight = 4 * np.sqrt(3 * n) / n
    A[:, 0] *= weight
    B[:, 0] *= weight
    A = A.reshape(-1, width)
    scale = np.linalg.norm(A, axis=0).clip(0.01)
    A /= scale
    w = (
        solve(A.T @ A + ridge * np.eye(width), A.T @ B.flatten(), assume_a="pos")
        / scale
    )
    b = (origins[:, -1] - origins[:, :-1] @ w) / n
    return {
        "weights": w.tolist(),
        "ridge": ridge,
        "offsets_eV_atom": b.tolist(),
        "compositions": sorted(set(map(float, x))),
        "response": 0.0,
        "arm": "formal",
    }


def at(rec, x):
    b = rec["offsets_eV_atom"]
    if len(b) == 1 and x not in rec["compositions"]:
        raise ValueError("No cross-use of specific controls")
    return {**rec, "offset": b[0] * (1 - x) + b[-1] * x}


def score(frames, X, y, rec):
    n = len(frames[0])
    z = np.array([a.get_chemical_symbols() for a in frames])
    w = np.asarray(rec["weights"])
    err = base(X, "formal", 0) + X[:, :, : len(w)] @ w - y
    err[:, 0] += n * np.array([at(rec, x)["offset"] for x in fraction(frames)])
    f = err[:, 1:].reshape(len(frames), n, 3)
    return {
        "energy_meV_atom": float(np.sqrt(np.mean(err[:, 0] ** 2)) * 1000 / n),
        "all": errors(f),
        "species": {s: errors(f[z == s]) for s in sorted(set(z.ravel()))},
    }


def frames(name, role):
    if name not in MIX or role not in ("train", "validation"):
        raise ValueError("Invalid split")
    root = STUDY / name / role
    manifest = read(root / "dataset.json")
    path = root / "data.extxyz"
    if sha256(path) != manifest["file"]:
        raise ValueError("Changed split")
    batch = load(path, ":")
    seed = (9400 if role == "train" else 9500) + INDEX[name]
    if len(batch) != (8 if role == "train" else 2) or len(
        {a.info["config_id"] for a in batch}
    ) != len(batch):
        raise ValueError("Frame count")
    for a in batch:
        if (
            a.info["role"] != role
            or int(a.info["group_id"]) != seed
            or a.info["system"] != name
            or fraction([a])[0] != int(name[-3:]) / 100
            or a.info["config_id"] not in manifest["records"]
        ):
            raise ValueError("Split mismatch")
    return batch


def run():
    model = Ionic(SPEC)
    group = [frames(n, "train") for n in MIX]
    train = functools.reduce(operator.iadd, group, [])
    X, y = data(train, model, DEST / "cache")
    x = fraction(train)
    models = {"pooled": regression(X, y, x, model.width)}
    for name in MIX:
        mask = x == int(name[-3:]) / 100
        models[name] = regression(X[mask], y[mask], x[mask], model.width)
    freeze = {
        "models": models,
        "inputs": {n: sha256(STUDY / n / "train/dataset.json") for n in MIX},
        "code": {
            k: sha256(Path(__file__).with_name(k))
            for k in ("mixture_fit.py", "ion_model.py", "ion_fit.py")
        },
    }
    write(DEST / "freeze.json", freeze)
    out = {}
    for name in MIX:
        valid = frames(name, "validation")
        A, b = data(valid, model, DEST / "cache")
        out[name] = {k: score(valid, A, b, models[k]) for k in (name, "pooled")}
    write(DEST / "validation.json", out)
    print(out)


if __name__ == "__main__":
    run()
