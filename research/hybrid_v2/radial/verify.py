"""Verify fused end-to-end predictions and checkpoint 200 fs NVE paths."""

import sys
import time

import numpy as np
import torch
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from salt_common import lease

from compact_mlff.physics import repulsion_cuda
from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..ms8.plan import atoms
from ..perturb import metrics
from . import model
from .design import OUT, plan


def validate(kind, mode, report):
    rows = read(plan.OUT / "plan.json")["rows"]
    ref = np.array(read(plan.OUT / "labels.json")["values"])
    predicted = []
    for k, fold in enumerate(report["folds"]):
        p = OUT / kind / f"fold-{k}-{mode}.json"
        if sha256(p) != fold["model"]:
            raise ValueError("Changed fit")
        calc = model.RadialHybrid(p, "cuda", True)
        for row in rows[k * 4 : k * 4 + 4]:
            if row["seed"] not in fold["held"]:
                raise ValueError("Leakage")
            a = atoms(row)
            a.info.clear()
            a.calc = calc
            predicted.append(np.r_[a.get_potential_energy(), a.get_forces().ravel()])
    v = np.stack(predicted)
    np.testing.assert_allclose(
        metrics.projected(v, rows), report["predicted_pair"], atol=1e-7, rtol=0
    )
    calc_metrics = metrics.metrics(v - ref, rows)
    for key, val in calc_metrics.items():
        if isinstance(val, dict):
            for s, d in val.items():
                np.testing.assert_allclose(d, report["all"][key][s], atol=1e-6, rtol=0)
        else:
            np.testing.assert_allclose(val, report["all"][key], atol=1e-6, rtol=0)
    return v.tolist()


def trajectory(a, mode, report):
    folder = OUT / "joint"
    p = folder / f"model-{mode}.json"
    if sha256(p) != report["model"]:
        raise ValueError("Fit mismatch")
    path = folder / f"nve-{mode}.json"
    identity = [
        sha256(p),
        sha256(__file__),
        sha256(model.__file__),
        sha256(repulsion_cuda.__file__),
    ]
    a.info.clear()
    a.calc = model.RadialHybrid(p, "cuda", True)
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    e0 = a.get_total_energy()
    data = []
    if path.exists():
        last = read(path)
        if identity != last["identity"]:
            raise ValueError("Changed trajectory")
        data = last["rows"]
        a.positions[:] = last["x"]
        a.set_momenta(last["p"])
    dyn = VelocityVerlet(a, timestep=units.fs)
    f = a.get_forces()
    while len(data) < 200 and (
        not data or (abs(data[-1][1]) <= 2 and data[-1][2] >= 1.4)
    ):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f = dyn.step(f)
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t)
        drift = 1000 * (a.get_total_energy() - e0) / len(a)
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        data.append([ms, float(drift), float(d.min())])
        if len(data) % 20 == 0 or abs(drift) > 2 or d.min() < 1.4:
            write(
                path,
                {
                    "identity": identity,
                    "rows": data,
                    "x": a.positions.tolist(),
                    "p": a.get_momenta().tolist(),
                },
                replace=True,
            )
    v = np.array(data)
    return {
        "steps": len(data),
        "peak_meV_atom": float(abs(v[:, 1]).max()),
        "median_ms": float(np.median(v[:, 0])),
        "min_A": float(v[:, 2].min()),
        "hash": sha256(path),
    }


def run(gpu):
    while not (OUT / "control/results.json").exists():
        time.sleep(10)
    start = train("mgcl2")[0]
    with lease(gpu):
        predictions = {}
        paths = {}
        for kind in ("joint", "trim", "control"):
            for mode, record in read(OUT / kind / "results.json").items():
                predictions[f"{kind}-{mode}"] = validate(kind, mode, record)
                if kind == "joint":
                    paths[mode] = trajectory(start.copy(), mode, record)
                    print(mode, paths[mode], flush=True)
        write(
            OUT / "verify.json",
            {
                "gpu": gpu,
                "predictions": predictions,
                "paths": paths,
                "code": sha256(__file__),
                "kernel": sha256(repulsion_cuda.__file__),
            },
        )


if __name__ == "__main__":
    run(int(sys.argv[1]))
