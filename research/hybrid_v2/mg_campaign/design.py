"""Geometry-only design matrices for the four predeclared representations."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..perturb import design as old
from ..revisit import fit as prior
from ..revisit.model import ModularHybrid
from .plan import OUT, PRIOR, atoms

MODES = ("cl_margin", "cl_angular", "control", "both")


def vector(model):
    enabled, _, _ = prior.MODES[model["variant"]]
    active = sorted([1, *[2 * k for k in enabled]])
    fit = model["fit"]
    return np.concatenate(
        [
            fit["weights"],
            model["radial"],
            np.array(fit["amplitudes"])[active] - 0.05,
            *[model["like"][k] for k in enabled],
            model["extra"],
        ]
    ), 96 * fit["offset"]


def project(data, mode):
    X, offset, R, L = data
    base = "dense" if prior.MODES[mode][1] else "short"
    M, dx, _, _ = prior.setup(mode, old.select(X, base), R, L)
    return M, offset - dx


def predict(data, model):
    M, offset = project(data, model["variant"])
    w, b = vector(model)
    values = M @ w + offset
    values[..., 0] += b
    return values


def job(row):
    path = OUT / "features" / (row["id"] + ".npz")
    meta = path.with_suffix(".json")
    if not meta.exists():
        a = atoms(row)
        a.info.clear()
        X, offset = old.matrix(a, read(old.ROOT / "model-short.json")["fit"])
        data = X, offset, prior.prior.evaluate(a, None), prior.design.evaluate(a, None)
        parity = {}
        for mode in MODES:
            src = PRIOR / f"model-{mode}.json"
            a.calc = ModularHybrid(src)
            expected = np.r_[a.get_potential_energy(), a.get_forces().ravel()]
            value = predict(data, read(src))
            np.testing.assert_allclose(value, expected, atol=2e-7, rtol=0)
            parity[mode] = float(abs(expected - value).max())
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, *data)
        tmp.replace(path)
        write(meta, {"hash": sha256(path), "parity": parity, "row": row})
    receipt = read(meta)
    if receipt["hash"] != sha256(path) or receipt["row"] != row:
        raise ValueError("Changed design")
    return receipt["hash"]


def load():
    arrays = []
    for row, h in zip(
        read(OUT / "training.json")["rows"], read(OUT / "features.json"), strict=True
    ):
        path = OUT / "features" / (row["id"] + ".npz")
        if sha256(path) != h:
            raise ValueError("Feature mismatch")
        with np.load(path) as z:
            arrays.append([z[k] for k in z.files])
    return tuple(np.stack(a) for a in zip(*arrays, strict=True))


if __name__ == "__main__":
    (OUT / "features").mkdir(exist_ok=True)
    with get_context("fork").Pool(8) as pool:
        hashes = pool.map(job, read(OUT / "training.json")["rows"])
    write(
        OUT / "geometry.json",
        {
            "code": sha256(__file__),
            "training": sha256(OUT / "training.json"),
            "original": sha256(old.__file__),
        },
    )
    write(OUT / "features.json", hashes)
