"""Label-free numerical checks on 40 fs microcanonical paths."""

import time
from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..landscape.screen import nve
from .features import train
from .model import LearnedHybrid
from .prepare import OUT


def check(item, root=OUT, calculator=LearnedHybrid):
    b, dt = item
    path = root / f"model-{b}.json"
    folder = root / f"trajectory-{b}"
    folder.mkdir(parents=True, exist_ok=True)
    calc = calculator(path)
    a = train("mgcl2")[0].copy()
    a.info.clear()
    a.calc = calc
    f = a.get_forces()
    direction = np.random.default_rng(81).normal(size=f.shape)
    direction /= np.linalg.norm(direction)
    step = 1e-4
    origin = a.positions.copy()
    a.positions[:] = origin + step * direction
    plus = a.get_potential_energy()
    a.positions[:] = origin - step * direction
    minus = a.get_potential_energy()
    a.positions[:] = origin
    err = float(abs((plus - minus) / (2 * step) + (f * direction).sum()))
    net = float(np.linalg.norm(f.sum(0)))
    if err > 1e-5 or net > 1e-7:
        raise ValueError("Force check")
    masks = []

    def evaluate(atoms):
        atoms.calc = calc
        e = atoms.get_potential_energy()
        masks.append(calc.gate > 0)
        return e, atoms.get_forces()

    identity = {"model": sha256(path), "code": sha256(__file__), "dt": dt}
    result = nve(a, evaluate, dt, folder, identity)
    # On resumption the checkpoint contains coordinates but no gates.
    if len(masks) != result["steps"] + 2:
        masks.clear()
        evaluate(a)
        for row in read(folder / f"nve-{dt}.json")["rows"]:
            a.positions[:] = row["x"]
            evaluate(a)
    result.update(
        gradient_error=err,
        net=net,
        mean_active=float(np.mean(masks[-result["steps"] :])),
        switches=int(np.count_nonzero(np.diff(np.array(masks), axis=0))),
        budget=b,
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    while not (OUT / "results.json").exists():
        time.sleep(10)
    with get_context("fork").Pool(4) as pool:
        results = pool.map(check, [(10, 1.0), (20, 1.0), (30, 1.0), (20, 0.5)])
    write(OUT / "dynamics.json", results)
