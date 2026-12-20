"""Matched continuation of hybrid baselines."""

import os
import sys
from pathlib import Path

import torch
from compact_mlff.data.split import sha256
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from bond_fit import check
from capacity_tails import summary
from representation import Replay, from_training
from rich_water import initialize, restore
from train_study import dataset, fit, residuals

ARMS = {
    "control": "hybrid",
    "angular": "angular3_4",
    "rich": "rich",
    "targeted": "rich",
}
EPOCHS = 4


def run(seed):
    cache = Path("runs/full_cache")
    root = Path(f"runs/rich-{seed}")
    initial = Path(f"runs/hybrid-{seed}/model.pt")
    ref = read(Path(f"evidence/hybrid/seed-{seed}.json"))
    assert (
        sha256(initial) == ref["fit.json"]["model"]
        and sha256(cache / "protocol.json") == ref["protocol.json"]["cache"]
    )
    write(
        root / "protocol.json",
        {
            "seed": seed,
            "epochs": EPOCHS,
            "initial": sha256(initial),
            "cache": sha256(cache / "protocol.json"),
            "scripts": {
                p: sha256(p)
                for p in [
                    "rich_fit.py",
                    "rich_water.py",
                    "representation.py",
                    "train_study.py",
                    "hybrid.py",
                    "capacity.py",
                    "physical_moe.py",
                    "bonding.py",
                    "decomposition.py",
                    "capacity_tails.py",
                    "bond_fit.py",
                    "force_loss.py",
                ]
            },
        },
    )
    sets, offset, frames = dataset(cache, "cuda")
    ids = [a.info["config_id"] for a in frames["train"]]
    expected = read(cache / "protocol.json")["ids"]["train"]
    if ids != expected or len(ids) != 1270 or len(sets["valid"]) != 158:
        raise ValueError("Unexpected split")
    for arm, kind in ARMS.items():
        print(seed, arm, flush=True)
        out = root / arm
        curriculum = None
        if arm == "targeted":
            dest = root / "replay.json"
            if dest.exists():
                import numpy as np

                record = read(dest)
                curriculum = Replay(ids, np.asarray(record["scores"]))
            else:
                curriculum = from_training(
                    initialize(kind, initial).cuda().requires_grad_(False),
                    sets["train"],
                    ids,
                    expected,
                )
            write(dest, curriculum.report(seed, EPOCHS))
        if not (out / "fit.json").exists():
            fit(
                out,
                "joint",
                seed,
                sets,
                offset,
                "cuda",
                EPOCHS,
                capacity=kind,
                initial=initial,
                learning_rate=0.00024,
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
    write(
        root / "complete.json",
        {
            f"{arm}/{key}": sha256(root / arm / key)
            for arm in ARMS
            for key in ["fit.json", "tails.json", "model.pt"]
        },
    )


if __name__ == "__main__":
    with (
        device(int(os.environ["CUDA_VISIBLE_DEVICES"])),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(int(sys.argv[1]))
