"""Replay the excluded melts on GPU and time NVE with the all-training fits."""

import sys
import time

import numpy as np
import torch
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..ms8.plan import atoms
from . import device, metrics
from .plan import OUT, ROOT


def replay(mode, arm, report, rows, reference):
    folder = ROOT if arm == "original" else OUT / arm
    pred = []
    for k, fold in enumerate(report["folds"]):
        path = folder / f"fold-{k}-{mode}.json"
        if sha256(path) != fold["model"]:
            raise ValueError("Fold")
        calc = device.DeviceHybrid(path)
        for row in rows[4 * k : 4 * k + 4]:
            if row["seed"] not in fold["held"]:
                raise ValueError("Leakage")
            a = atoms(row)
            a.info.clear()
            a.calc = calc
            pred.append(np.r_[a.get_potential_energy(), a.get_forces().ravel()])
    pred = np.asarray(pred)
    np.testing.assert_allclose(
        metrics.projected(pred, rows), report["predicted_pair"], atol=1e-7, rtol=0
    )
    observed = metrics.metrics(pred - reference, rows)
    for key, val in observed.items():
        if isinstance(val, dict):
            for k, v in val.items():
                np.testing.assert_allclose(v, report["all"][key][k], atol=1e-6, rtol=0)
        else:
            np.testing.assert_allclose(val, report["all"][key], atol=1e-6, rtol=0)
    return pred.tolist()


def trajectory(start, mode, arm, report):
    bundle = OUT / arm / f"model-{mode}.json"
    if sha256(bundle) != report["model"]:
        raise ValueError("Final fit mismatch")
    path = OUT / arm / f"nve-{mode}.json"
    identity = [sha256(bundle), sha256(__file__), sha256(device.__file__)]
    a = start.copy()
    a.info.clear()
    a.calc = device.DeviceHybrid(bundle)
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    e0 = a.get_total_energy()
    rows = []
    if path.exists():
        last = read(path)
        if last["identity"] != identity:
            raise ValueError("Trajectory mismatch")
        rows = last["rows"]
        a.positions[:] = last["x"]
        a.set_momenta(last["p"])
    dyn = VelocityVerlet(a, timestep=units.fs)
    f = a.get_forces()
    while len(rows) < 200 and (
        not rows or (abs(rows[-1][1]) <= 2 and rows[-1][2] >= 1.4)
    ):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f = dyn.step(f)
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t)
        drift = 1000 * (a.get_total_energy() - e0) / len(a)
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        rows.append([ms, float(drift), float(d.min()), float((a.calc.gate > 0).mean())])
        if len(rows) % 20 == 0 or abs(drift) > 2 or d.min() < 1.4:
            write(
                path,
                {
                    "identity": identity,
                    "rows": rows,
                    "x": a.positions.tolist(),
                    "p": a.get_momenta().tolist(),
                },
                replace=True,
            )
    v = np.array(rows)
    return {
        "steps": len(rows),
        "median_ms": float(np.median(v[:, 0])),
        "mean_ms": float(v[:, 0].mean()),
        "peak_meV_atom": float(abs(v[:, 1]).max()),
        "minimum_A": float(v[:, 2].min()),
        "activity": float(v[:, 3].mean()),
        "trajectory": sha256(path),
    }


def run(gpu):
    while not (OUT / "results.json").exists():
        time.sleep(15)
    results = read(OUT / "results.json")
    plan = read(OUT / "plan.json")
    ref = np.array(read(OUT / "labels.json")["values"])
    start = train("mgcl2")[0]
    with lease(gpu):
        if torch.cuda.device_count() != 1:
            raise ValueError("GPU mapping")
        observed = {}
        paths = {}
        for mode in plan["modes"]:
            for arm, report in results[mode].items():
                key = f"{mode}-{arm}"
                observed[key] = replay(mode, arm, report, plan["rows"], ref)
                if arm != "original":
                    paths[key] = trajectory(start, mode, arm, report)
                    print(key, paths[key], flush=True)
        write(
            OUT / "gpu-replay.json",
            {
                "gpu": gpu,
                "device": torch.cuda.get_device_name(),
                "source": sha256(__file__),
                "runtime": sha256(device.__file__),
                "results": sha256(OUT / "results.json"),
                "predictions": observed,
                "nve": paths,
            },
        )


if __name__ == "__main__":
    run(int(sys.argv[1]))
