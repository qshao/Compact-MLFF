"""Restartable matched-data capacity and routing experiment."""

import os
import time
from pathlib import Path

import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent import graph
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from accelerated import Engine
from archived_comparison import compare
from bond_fit import check
from capacity import CASES, CapacityWater, restore
from capacity_audit import audit
from common import ROOT
from train_study import EPOCHS, dataset, fit
from trajectory_study import trajectory

CACHE = Path("runs/full_cache")
GPU = (
    int(os.environ.get("CUDA_VISIBLE_DEVICES") or "0") if __name__ == "__main__" else 0
)
OUT = Path(f"runs/capacity{GPU}")
PLAN = {37123 + GPU: ["m", "moe", "xs", "s", "l", "xl"]}
SCRIPTS = [
    "capacity.py",
    "capacity_reference.py",
    "capacity_study.py",
    "capacity_audit.py",
    "train_study.py",
    "bonding.py",
    "bond_fit.py",
    "decomposition.py",
    "trajectory_study.py",
    "accelerated.py",
    "lammps_water.py",
    "archived_comparison.py",
]


def timed(fn):
    for _ in range(5):
        fn()
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 50)
    return times


def evaluate(folder, sets, frames):
    fit_record = read(folder / "fit.json")
    calc = restore(folder / "model.pt", "cuda")
    model = calc.model.requires_grad_(False)
    record = audit(model, sets["valid"][:12])
    test = []
    for idx in (0, 7):
        g = graph(frames["valid"][idx], model.config, "cuda")
        e, f, _ = model.predict(g)
        engine = Engine(model, g, "native")
        engine.capture()
        y, z = engine.evaluate(g)
        torch.testing.assert_close(y, e, atol=1e-8, rtol=0)
        torch.testing.assert_close(z, f, atol=1e-8, rtol=0)
        a = frames["valid"][idx]
        rmse = float((f - f.new_tensor(a.arrays["force"])).square().mean().sqrt())
        if abs(rmse - fit_record["frame_force_rmse"][idx]) > 1e-8:
            raise ValueError("Validation disagreement")
        test.append([float((y - e).abs()), float((z - f).abs().max()), rmse])
        if idx == 0:
            record["direct_ms"] = timed(lambda g=g: model.predict(g))
            record["replay_ms"] = timed(lambda engine=engine, g=g: engine.step(g[0]))
    record["parity"] = test
    write(folder / "diagnostics.json", record)


def run():
    ids = read(CACHE / "protocol.json")["ids"]
    if {k: len(v) for k, v in ids.items()} != {"train": 1270, "valid": 158}:
        raise ValueError("Incomplete study split")
    write(
        OUT / "protocol.json",
        {
            "plan": PLAN,
            "epochs": EPOCHS,
            "sizes": {k: list(v) for k, v in CASES.items()},
            "cache": sha256(CACHE / "protocol.json"),
            "hashes": {p: sha256(p) for p in SCRIPTS},
            "latent": sha256(ROOT / "src/compact_mlff/latent/model.py"),
            "device": torch.cuda.get_device_name(),
            "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
            "torch": str(torch.__version__),
        },
    )
    write(OUT / "archives.json", compare(158))
    print("Loading training and validation responses", flush=True)
    sets, offset, frames = dataset(CACHE, "cuda")
    print("Loaded", torch.cuda.memory_allocated(), flush=True)
    records = {}
    for seed, names in PLAN.items():
        for name in names:
            folder = OUT / f"{name}-{seed}"
            print(folder, flush=True)
            parity = folder / "gradient.json"
            if not parity.exists():
                torch.manual_seed(seed)
                m = CapacityWater(name).cuda()
                write(
                    parity, {"errors": check(m, frames["train"][0], sets["train"][0])}
                )
            if not (folder / "fit.json").exists():
                fit(folder, "joint", seed, sets, offset, "cuda", EPOCHS, capacity=name)
            result = read(folder / "fit.json")
            if result["model"] != sha256(folder / "model.pt"):
                raise ValueError("Checkpoint changed")
            print(
                "RMSE",
                folder,
                result["energy_meV_atom"],
                result["force_eV_A"],
                flush=True,
            )
            if not (folder / "diagnostics.json").exists():
                evaluate(folder, sets, frames)
            records[folder.name] = {
                k: sha256(folder / k)
                for k in ("gradient.json", "fit.json", "diagnostics.json")
            }
            torch.cuda.empty_cache()
    write(OUT / "fits.json", records)
    for seed, names in PLAN.items():
        for name in names:
            if name not in ("moe", "m", "xs"):
                continue
            folder = OUT / f"{name}-{seed}"
            for idx in (0, 7):
                dest = folder / f"md-{idx}"
                if (dest / "result.json").exists():
                    continue
                if dest.exists():
                    dest.rename(dest.with_name(f"interrupted-{idx}-{time.time_ns()}"))
                calc = restore(folder / "model.pt", "cuda")
                row = trajectory(dest, calc, frames["valid"][idx], 2000)
                write(dest / "result.json", row)
                print(dest, row["steps"], row["failure"], flush=True)
    write(
        OUT / "complete.json",
        {str(p.relative_to(OUT)): sha256(p) for p in OUT.glob("*/md-*/result.json")},
    )


if __name__ == "__main__":
    with device(GPU), torch.cuda.stream(torch.cuda.Stream()):
        run()
        if not (OUT / "mace.json").exists():
            from capacity_reference import benchmark

            benchmark("cuda", OUT)
