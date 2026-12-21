"""Label-free Jacobians and independent ASE parity for each new geometry."""

from multiprocessing import get_context

import numpy as np
import torch

from compact_mlff.study.storage import read, sha256, write

from ..adaptive.model import direct_models
from ..auto_physics import cores
from ..experts.cache import inputs
from ..ms8.plan import atoms
from ..switched.model import SwitchedHybrid, ex, kernel
from .plan import OUT, ROOT


def matrix(a, fit):
    g, base = inputs(a)
    x, c, z, i, j, _ = g
    m, extra = direct_models()
    f, _, _, r = m.local(*g)
    core, damp, adaptive, *_ = kernel.local(g, "adaptive")
    dense = kernel.local(g, "dense")[2]
    response = ex.stationary(base, damp, torch.zeros_like(damp))[0]
    fixed = (
        cores(g, m, [fit["decay"]]) @ x.new_tensor(fit["amplitudes"])
        + m.electro(x, c, z, i, j, r, m.formal[z])
        + core
        + response
    )
    offset = np.r_[
        fixed.item(),
        -torch.autograd.grad(fixed, x, retain_graph=True)[0].numpy().ravel(),
    ]
    columns = torch.cat([f, extra.local(*g)[0][42:], adaptive, dense[9:]])
    grads = [
        torch.autograd.grad(columns, x, w, is_grads_batched=True, retain_graph=True)[0]
        for w in torch.eye(len(columns), dtype=x.dtype).split(12)
    ]
    X = torch.cat([columns.detach()[None], -torch.cat(grads).flatten(1).T]).numpy()
    return X, offset


def select(x, mode):
    if mode == "short":
        return x[..., :711]
    if mode == "adaptive":
        return x[..., :743]
    if mode == "dense":
        return np.concatenate([x[..., :711], x[..., 743:]], -1)
    raise ValueError(mode)


def job(row):
    path = OUT / "features" / (row["id"] + ".npz")
    meta = path.with_suffix(".json")
    if not meta.exists():
        a = atoms(row)
        a.info.clear()
        X, offset = matrix(a, read(ROOT / "model-short.json")["fit"])
        parity = {}
        for mode in ("short", "adaptive", "dense"):
            calc = SwitchedHybrid(ROOT / f"model-{mode}.json")
            a.calc = calc
            prediction = np.r_[a.get_potential_energy(), a.get_forces().ravel()]
            expected = select(X, mode) @ np.r_[calc.fit["weights"], calc.extra] + offset
            expected[0] += len(a) * calc.fit["offset"]
            np.testing.assert_allclose(prediction, expected, rtol=0, atol=2e-7)
            parity[mode] = float(abs(prediction - expected).max())
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, X=X, offset=offset)
        tmp.replace(path)
        write(meta, {"sha": sha256(path), "parity": parity})
    if read(meta)["sha"] != sha256(path):
        raise ValueError("Changed Jacobian")
    return sha256(path)


def run():
    write(
        OUT / "design.json",
        {
            "code": sha256(__file__),
            "plan": sha256(OUT / "plan.json"),
            "kernel": sha256(kernel.__file__),
            "prior": sha256(ROOT / "results.json"),
        },
    )
    (OUT / "features").mkdir(exist_ok=True)
    with get_context("fork").Pool(8) as pool:
        write(OUT / "features.json", pool.map(job, read(OUT / "plan.json")["rows"]))


if __name__ == "__main__":
    run()
