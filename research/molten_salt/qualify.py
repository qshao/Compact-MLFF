"""NaCl training-only numerical checks, freeze and independent confirmation."""

import sys
from pathlib import Path

import numpy as np
import torch
from ase.io import read as load

from audit_qe import audit
from dataset import errors
from ion_fit import FOLDER, restore
from ion_model import graph
from reference import BASE, point
from salt_common import BRANCHES, OUT, crystal, lease, read, sha256, write
from selection import frame, pool

SEED = 7499
STEPS = [11000, 13500, 16500, 19000]
CONF = FOLDER / "confirmation"


def evaluate(model, a):
    e, f = model.predict(graph(a, model.species, model.cutoff))
    return float(e), f.numpy()


def landscape(model, a):
    rng = np.random.default_rng(7488)
    b = a.copy()

    def check(direction):
        _, forces = evaluate(model, b)
        h = 1e-5
        pert = b.copy()
        pert.positions += h * direction
        hi = evaluate(model, pert)[0]
        pert.positions -= 2 * h * direction
        lo = evaluate(model, pert)[0]
        return float(abs((hi - lo) / (2 * h) + (forces * direction).sum()))

    direction = rng.normal(size=(len(a), 3))
    direction /= np.linalg.norm(direction)
    fd = [check(direction)]
    d = b.get_all_distances(mic=True)
    d[a.numbers[:, None] == a.numbers[None, :]] = np.inf
    i, j = np.unravel_index(d.argmin(), d.shape)
    u = a.get_distance(i, j, mic=True, vector=True) / d[i, j]
    direction = np.zeros_like(direction)
    direction[j] = u
    scan = []
    for r in np.linspace(d[i, j], 1.55, 16):
        b.positions[j] = a.positions[j] + (r - d[i, j]) * u
        e, f = evaluate(model, b)
        scan.append([float(r), e, float(f[j] @ u)])
        if len(scan) in [1, 8, 16]:
            fd.append(check(direction))
    # Check the actual neighbor-list change across the cutoff.
    b = a.copy()
    dist = a.get_all_distances(mic=True)
    i, j = np.unravel_index(abs(dist - model.cutoff).argmin(), dist.shape)
    u = a.get_distance(i, j, mic=True, vector=True) / dist[i, j]
    b.positions[j] += (model.cutoff - dist[i, j]) * u
    direction[:] = 0
    direction[j] = u
    fd.append(check(direction))
    return {"fd_eV_A": fd, "contact_A_eV_eV_A": scan}


def freeze():
    from salt_md import passes

    arm = read(FOLDER / "selection.json")["selected"]
    metrics = read(FOLDER / "validation.json")[arm]
    path = FOLDER / f"{arm}.json"
    model = restore(read(path))
    frames = load(OUT / "train.extxyz", ":")
    group = {str(a.info["group_id"]): a for a in frames}
    if set(group) != {"7401", "7402", "7403"}:
        raise ValueError("Unexpected training groups")
    tests = {k: landscape(model, a) for k, a in group.items()}
    ok = passes(metrics) and all(
        max(t["fd_eV_A"]) <= 1e-4 and t["contact_A_eV_eV_A"][-1][2] > 0
        for t in tests.values()
    )
    result = {
        "passed": ok,
        "arm": arm,
        "parameters": sha256(path),
        "landscape": tests,
        "seed": SEED,
        "steps": STEPS,
        "code": sha256(FOLDER_CODE),
        "validation": sha256(FOLDER / "validation.json"),
    }
    write(FOLDER / "freeze.json", result)
    print(arm, metrics, ok)
    return ok


FOLDER_CODE = Path(__file__).with_name("ion_model.py")


def confirm(gpu, mode):
    from salt_md import passes

    frozen = read(FOLDER / "freeze.json")
    if (
        not frozen["passed"]
        or frozen["code"] != sha256(FOLDER_CODE)
        or frozen["seed"] != SEED
        or frozen["steps"] != STEPS
    ):
        raise ValueError("No qualified freeze")
    model = restore(read(FOLDER / (frozen["arm"] + ".json"), frozen["parameters"]))
    BRANCHES[SEED] = (1150, 1.0)
    if mode == "generate":
        from melt import Frozen, branch

        with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
            branch(SEED, Frozen(crystal()), gpu, 20000)
        return
    if mode != "score":
        raise ValueError(mode)
    rows = pool(SEED)
    dE = []
    dF = []
    records = {}
    for step in STEPS:
        key = f"{SEED}-{step}"
        a = frame(rows[key])
        folder = CONF / key
        with lease(gpu):
            label = point(a, folder, BASE)
        records[key] = audit(folder)
        e, f = evaluate(model, a)
        dE.append(1000 * (e - label["energy"]) / len(a))
        dF.append(f - label["forces"])
    df = np.asarray(dF)
    metrics = {
        "energy_meV_atom": float(np.mean(np.square(dE)) ** 0.5),
        "all": errors(df),
        "species": {
            s: errors(df[:, np.array(a.get_chemical_symbols()) == s])
            for s in ("Na", "Cl")
        },
    }
    write(
        CONF / "decision.json",
        {
            "metrics": metrics,
            "passed": passes(metrics),
            "records": records,
            "freeze": sha256(FOLDER / "freeze.json"),
        },
    )
    print(metrics)


if __name__ == "__main__":
    if sys.argv[2] == "freeze":
        if not freeze():
            raise SystemExit(1)
    else:
        confirm(int(sys.argv[1]), sys.argv[2])
