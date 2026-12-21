"""Matched CPU single-point timings. Reuse one local vector only for timing and parity."""

import time

import numpy as np
import torch
from ion_model import graph
from polarization import Induction

from compact_mlff.physics.ionic_response import Response
from compact_mlff.study.storage import read, sha256, write

from ..ms8 import refit
from .cache import ALPHA, MG, MODES, OUT, train


def evaluate(a, fit, mode):
    if mode in ("local", "formal", "direct", "three"):
        return refit.corrected("mgcl2", {**fit, "mode": mode}, a)
    base, f = refit.corrected("mgcl2", {**fit, "mode": "formal"}, a)
    x, c, z, *_ = graph(a, MG)
    x.requires_grad_()
    solver = Induction(c, limit=10)
    q = x.new_tensor(MG.charge)[z]
    alpha = x.new_tensor(ALPHA)[z]
    model = Response(x, q, z, alpha, solver.k, solver.weights, solver.self_field)
    terms = ("charge2", "dipole") if mode == "uncoupled2" else (mode,)
    correction = sum(
        model.solve(hardness=MODES[m][0], dipoles=MODES[m][1])[0] for m in terms
    )
    return base + correction.item(), f - torch.autograd.grad(correction, x)[0].numpy()


def run():
    path = refit.BASE / "fits/mgcl2/previous-baseline.json"
    fit = read(path, read(path.parent / "freeze.json")["files"][path.name])["fit"]
    data = train("mgcl2")
    timings = {
        m: [] for m in ("local", "formal", "direct", "three", *MODES, "uncoupled2")
    }
    rng = np.random.default_rng(533)
    indices = [0, 0, 36, 70, 104, 144, 186, 220, 254]
    for index, i in enumerate(indices):
        a = data[i]
        values = {}
        for m in rng.permutation(list(timings)):
            start = time.perf_counter()
            e, f = evaluate(a, fit, m)
            elapsed = 1000 * (time.perf_counter() - start)
            values[str(m)] = np.r_[e, f.ravel()]
            if index:
                timings[m].append(elapsed)
        while not (OUT / "complete.json").is_file():
            time.sleep(5)
        name = a.info["config_id"] + ".json"
        v = np.array(read(OUT / "rows" / name, read(OUT / "complete.json")[name])["v"])
        for j, m in enumerate(MODES):
            np.testing.assert_allclose(
                values[m] - values["formal"], v[j], rtol=1e-8, atol=1e-8
            )
        np.testing.assert_allclose(
            values["uncoupled2"] - values["formal"], v[0] + v[1], rtol=1e-8, atol=1e-8
        )
        print("Checked", i, flush=True)
    med = {k: float(np.median(v)) for k, v in timings.items()}
    write(
        OUT / "timing.json",
        {
            "model": sha256(path),
            "code": sha256(__file__),
            "indices": indices[1:],
            "ms": timings,
            "median_ms": med,
            "threads": torch.get_num_threads(),
        },
    )
    print(med)


if __name__ == "__main__":
    run()
