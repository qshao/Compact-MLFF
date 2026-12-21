"""Training-only derivative and cutoff crossing checks before drawing fresh melts."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..revisit import model
from . import fit, prepare, sample
from .plan import OUT, atoms, moved, train


def check(task):
    key, index = task
    path = fit.model_path(key)
    f = read(OUT / "freeze.json")
    if sha256(path) != f["models"][key]:
        raise ValueError("Changed model")
    calc = model.ModularHybrid(path)
    a = frames[index].copy()
    a.info.clear()
    a.calc = calc
    force = a.get_forces()
    rng = np.random.default_rng(101 + index)
    u = rng.normal(size=force.shape)
    u /= np.linalg.norm(u)

    def fd(obj, direction, h):
        center = obj.positions.copy()
        obj.calc = calc
        ref = (obj.get_forces() * direction).sum()
        obj.positions[:] = center - h * direction
        left = obj.get_potential_energy()
        obj.positions[:] = center + h * direction
        right = obj.get_potential_energy()
        obj.positions[:] = center
        return abs(float(ref - (left - right) / (2 * h)))

    out = {"direction": fd(a, u, 1e-5), "net": float(np.linalg.norm(force.sum(0)))}
    if index == 0:
        d = a.get_all_distances(mic=True)
        i, j = np.unravel_index(abs(d - 5.8).argmin(), d.shape)
        b, v = moved(a, i, j, 5.8)
        u[:] = 0
        u[i] = -0.5 * v
        u[j] = 0.5 * v
        out["crossing"] = fd(b, u, 1e-5)
        b.positions[:] -= u * 1e-6
        left = b.get_forces()
        b.positions[:] += u * 2e-6
        out["jump"] = float(np.linalg.norm(b.get_forces() - left, axis=1).max())
    if index >= 13:
        r = training[2 * (index - 13) + 1]
        i, j = r["pair"]
        u[:] = 0
        u[i] = -0.5 * np.array(r["radial"])
        u[j] = -u[i]
        out["compression"] = fd(a, u, 1e-5)
    return out


def run():
    global training, frames
    frozen = read(OUT / "freeze.json")
    results = read(fit.FOLDER / "results.json", frozen["results"])
    training = read(OUT / "training.json", frozen["training"])["rows"]
    data = train("mgcl2")
    frames = [data[p["index"]] for p in read(OUT / "grid.json")["parents"]] + [
        atoms(r) for r in training[1::2]
    ]
    keys = sorted({frozen["primary"], frozen["reference"]})
    records = {}
    with get_context("fork").Pool(8) as pool:
        for key in keys:
            rows = pool.map(check, [(key, i) for i in range(len(frames))])
            worst = max(max(v.values()) for v in rows)
            terminal = results[key]["grid"]["full"]["terminal_min"]
            records[key] = {
                "rows": rows,
                "worst": worst,
                "terminal": terminal,
                "passed": worst <= 1e-4 and terminal > 0,
            }
            print(key, worst, terminal)
    write(
        OUT / "checks.json",
        {
            "freeze": sha256(OUT / "freeze.json"),
            "records": records,
            "passed": all(v["passed"] for v in records.values()),
            "code": sha256(__file__),
            "model": sha256(model.__file__),
            "prepare": sha256(prepare.__file__),
            "sampler": sha256(sample.__file__),
        },
    )


if __name__ == "__main__":
    run()
