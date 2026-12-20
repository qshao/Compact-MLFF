"""Small matched CPU experiment isolating the physical gate from uniform mixing."""

from pathlib import Path

import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent.experiment import save
from compact_mlff.study.storage import read, write

from bond_fit import check
from capacity_tails import summary
from physical_moe import PhysicalWater, restore
from train_study import EPOCHS, dataset, residuals, update

OUT = Path("runs/physical_pilot")
SEED = 37123


def pilot(key, sets, offset, frames):
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    model = PhysicalWater(key)
    opt = torch.optim.Adam(model.parameters(), lr=0.004, foreach=False)
    checkpoint = folder / "resume.pt"
    train = sets["train"]
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        history = state["loss"]
    for epoch in range(len(history), EPOCHS):
        opt.param_groups[0]["lr"] = (
            0.004
            * (0.3 if epoch >= 0.6 * EPOCHS else 1)
            * (0.2 if epoch >= 0.85 * EPOCHS else 1)
        )
        indices = np.random.default_rng(SEED + epoch).permutation(len(train))
        loss = float(
            torch.stack(
                [update(model, opt, train[idx], False) for idx in indices]
            ).mean()
        )
        if not np.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        history.append(loss)
        save(
            checkpoint,
            {
                "optimizer": opt.state_dict(),
                "weights": model.state_dict(),
                "loss": history,
            },
        )
        print(key, epoch + 1, loss, flush=True)
    path = folder / "model.pt"
    if not path.exists():
        correction = -float(
            torch.stack(
                [residuals(model, row, False, False)[0].detach() for row in train]
            ).mean()
        )
        save(
            path,
            {
                "weights": model.state_dict(),
                "capacity": key,
                "offset": offset + correction,
            },
        )
    calc = restore(path)
    parity = check(calc.model, frames["valid"][0], sets["valid"][0])
    calc.model.requires_grad_(False)
    errors = [residuals(calc.model, row, False, False) for row in sets["valid"]]
    force = torch.stack([f for _, f in errors]).numpy()
    energy = 1000 * (
        torch.stack([e.detach() for e, _ in errors]).numpy() + calc.offset - offset
    )
    result = summary(
        force,
        energy,
        [a.info["config_id"] for a in frames["valid"]],
        frames["valid"][0].get_chemical_symbols(),
    )
    result.update(
        model=sha256(path),
        loss=history,
        parity=parity,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    write(folder / "result.json", result)
    print(key, result["energy_rmse"], result["component_rmse"], flush=True)


if __name__ == "__main__":
    cache = Path("runs/responses")
    sets, offset, frames = dataset(cache, "cpu")
    if (len(sets["train"]), len(sets["valid"])) != (48, 12):
        raise ValueError("Expected the original development subset")
    write(
        OUT / "protocol.json",
        {
            "cache": sha256(cache / "protocol.json"),
            "seed": SEED,
            "epochs": EPOCHS,
            "sources": {
                p: sha256(p)
                for p in (
                    "physical_pilot.py",
                    "physical_moe.py",
                    "capacity.py",
                    "train_study.py",
                    "capacity_tails.py",
                    "bonding.py",
                )
            },
        },
    )
    for name in ("physical", "uniform"):
        if not (OUT / name / "result.json").exists():
            pilot(name, sets, offset, frames)
