"""Prepare reusable per-frame Jacobians from training data only."""

from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from ase.io import read as load
from ion_fit import design
from ion_model import DEFAULT_SPECIES, Ionic, graph

from .salts_v2 import MG, RUNS, correction, read, sha256

HERE = Path(__file__).resolve().parent
DATA = RUNS / "hybrid_v2/train256/datasets"
OUT = RUNS / "hybrid_v2/curves"
SPEC = {"nacl": DEFAULT_SPECIES, "mgcl2": MG}
SIZES = (32, 64, 128, 256)


def train(name):
    allowed = {
        "nacl": {7401, 7402, 7403, *range(7601, 7616)},
        "mgcl2": {9400, *range(9201, 9213)},
    }[name]
    root = DATA / name
    manifest = read(root / "manifest.json")
    path = root / "train-256.extxyz"
    full = path.read_bytes()
    for n in SIZES:
        p = root / f"train-{n}.extxyz"
        b = p.read_bytes()
        if (
            sha256(p) != manifest["files"][p.name]
            or not full.startswith(b)
            or b.count(b"config_id=") != n
        ):
            raise ValueError("Invalid prefix")
    frames = load(path, ":")
    if len({a.info["config_id"] for a in frames}) != 256 or len(frames) != 256:
        raise ValueError("Invalid frame count")
    for i, a in enumerate(frames):
        d = a.info
        if (
            d["role"] != "train"
            or d["system"] != name
            or int(d["group_id"]) not in allowed
        ):
            raise ValueError("Unexpected split")
        if name == "mgcl2" and (
            d["variant"] != ("original", "outer")[i % 2]
            or d["config_id"].rsplit("-", 1)[0]
            != frames[i - i % 2].info["config_id"].rsplit("-", 1)[0]
        ):
            raise ValueError("Broken pair")
    return frames


@lru_cache
def models(name):
    primary, extra = Ionic(SPEC[name]), Ionic(SPEC[name])
    extra.shells.sub_(0.3)
    return primary, extra


def matrix(name, a):
    primary, extra = models(name)
    g = graph(a, SPEC[name])
    D = design(primary, g)
    x = g[0].detach().requires_grad_()
    col = extra.local(x, *g[1:])[0][42:]
    grads = [
        torch.autograd.grad(col, x, b, is_grads_batched=True, retain_graph=True)[0]
        for b in torch.eye(len(col), dtype=x.dtype).split(12)
    ]
    add = torch.cat([col.detach()[None], -torch.cat(grads).flatten(1).T], 0).numpy()
    blocks = [D[:, :372], add, D[:, [-4, -3]]]
    if name == "mgcl2":
        blocks.extend(correction(a, k)[:, None] for k in (0, 3))
    return np.concatenate(blocks, axis=1)


@lru_cache
def tag(name):
    return "-".join(
        sha256(p)
        for p in [
            DATA / name / "manifest.json",
            Path(__file__),
            HERE / "salts_v2.py",
            *[
                HERE.parent / "molten_salt" / p
                for p in (
                    "ion_model.py",
                    "ion_fit.py",
                    "polarization.py",
                    "mg_response.py",
                )
            ],
        ]
    )


def cache(job):
    name, a = job
    p = OUT / name / (a.info["config_id"] + ".npz")
    if not p.exists():
        temp = p.with_suffix(".tmp.npz")
        np.savez(temp, D=matrix(name, a), tag=tag(name))
        temp.replace(p)
    return p


def arrays(name, frames):
    def row(a):
        with np.load(cache((name, a))) as f:
            if f["tag"] != tag(name):
                raise ValueError("Stale Jacobian")
            return f["D"]

    return np.stack([row(a) for a in frames]), np.stack(
        [np.r_[a.get_potential_energy(), a.get_forces().ravel()] for a in frames]
    )


if __name__ == "__main__":
    jobs = []
    for name in SPEC:
        (OUT / name).mkdir(parents=True, exist_ok=True)
        jobs.extend((name, a) for a in train(name))
    with get_context("fork").Pool(12) as pool:
        for i, p in enumerate(pool.imap_unordered(cache, jobs), 1):
            if i % 32 == 0:
                print(i, p, flush=True)
