"""Full development training and validation for the physically guided model."""

import os
import time
from pathlib import Path

import torch
from compact_mlff.data.split import sha256
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from bond_fit import check
from capacity_tails import summary
from hybrid import HybridWater, restore
from train_study import EPOCHS, dataset, fit, residuals
from trajectory_study import trajectory


def run(seed, tail_weight=0.0, tail_fraction=0.05, geometry=False):
    cache = Path("runs/full_cache")
    kind = "geometry" if geometry else ("tail" if tail_weight else "hybrid")
    out = Path(f"runs/{kind}-{seed}")
    write(
        out / "protocol.json",
        {
            "seed": seed,
            "tail_weight": tail_weight,
            "tail_fraction": tail_fraction,
            "geometry": geometry,
            "epochs": EPOCHS,
            "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
            "cache": sha256(cache / "protocol.json"),
            "scripts": {
                p: sha256(p)
                for p in [
                    "hybrid_fit.py",
                    "hybrid.py",
                    "capacity.py",
                    "physical_moe.py",
                    "train_study.py",
                    "force_loss.py",
                    "force_curriculum.py",
                    "bonding.py",
                    "decomposition.py",
                    "trajectory_study.py",
                    "capacity_tails.py",
                ]
            },
        },
    )
    sets, offset, frames = dataset(cache, "cuda")
    if (len(sets["train"]), len(sets["valid"])) != (1270, 158):
        raise ValueError("Wrong development split")
    curriculum = None
    if geometry:
        from force_curriculum import from_training

        curriculum = from_training(
            sets["train"],
            [a.info["config_id"] for a in frames["train"]],
            read(cache / "protocol.json")["ids"]["train"],
        )
        write(out / "curriculum.json", curriculum.report(seed, EPOCHS))
    if not (out / "fit.json").exists():
        torch.manual_seed(seed)
        print(
            "Training parity",
            check(HybridWater().cuda(), frames["train"][0], sets["train"][0]),
            flush=True,
        )
        fit(
            out,
            "joint",
            seed,
            sets,
            offset,
            "cuda",
            EPOCHS,
            capacity="hybrid",
            tail_weight=tail_weight,
            tail_fraction=tail_fraction,
            curriculum=curriculum,
        )
    ref = read(out / "fit.json")
    path = out / "model.pt"
    if sha256(path) != ref["model"]:
        raise ValueError("Checkpoint changed")
    if not (out / "tails.json").exists():
        model = restore(path, "cuda").model
        valid = frames["valid"]
        parity = check(model, valid[0], sets["valid"][0])
        model.requires_grad_(False)
        errors = [residuals(model, row, False, False) for row in sets["valid"]]
        df = torch.stack([f for _, f in errors]).cpu().numpy()
        de = 1000 * (
            torch.stack([e.detach() for e, _ in errors]).cpu().numpy()
            + ref["correction"]
        )
        d = summary(
            df,
            de,
            [a.info["config_id"] for a in valid],
            valid[0].get_chemical_symbols(),
        )
        if (
            abs(d["component_rmse"] - ref["force_eV_A"]) > 1e-8
            or abs(d["energy_rmse"] - ref["energy_meV_atom"]) > 1e-8
        ):
            raise ValueError("Validation mismatch")
        d["parity"] = parity
        write(out / "tails.json", d)
        print(
            "Validation",
            d["component_rmse"],
            d["energy_rmse"],
            d["frame_rmse"],
            flush=True,
        )
    for idx in (0, 7):
        dest = out / f"md-{idx}"
        if (dest / "result.json").exists():
            continue
        if dest.exists():
            dest.rename(dest.with_name(f"interrupted-{idx}-{time.time_ns()}"))
        row = trajectory(dest, restore(path, "cuda"), frames["valid"][idx], 2000)
        write(dest / "result.json", row)
        print(idx, row["steps"], row["failure"], flush=True)
    write(
        out / "complete.json",
        {
            p: sha256(out / p)
            for p in [
                "protocol.json",
                *(["curriculum.json"] if geometry else []),
                "fit.json",
                "tails.json",
                "md-0/result.json",
                "md-7/result.json",
            ]
        },
    )


if __name__ == "__main__":
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    with device(gpu), torch.cuda.stream(torch.cuda.Stream()):
        run(37123 + gpu)
