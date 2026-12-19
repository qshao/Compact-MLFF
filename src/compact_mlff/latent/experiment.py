"""Controlled, restartable engineering study on the canonical water split."""

import time
from dataclasses import asdict

import numpy as np
import torch
from ase.io import iread

from ..data.split import sha256
from ..study.storage import read, write
from . import Config, LatentCalculator, LatentWater, graph

HASHES = {
    "train": "584856ceb03ac31d07f84aa9ffb35cbdce2c03f9558552e0a08365981600d526",
    "valid": "960453361192b2008a5479c597a108ae09e0b5c559f8232a0adc9810bcd6c2e5",
}
CASES = {
    "local6": Config(cutoff=6, rank=0, electrostatic=False, repulsion=False),
    "local": Config(rank=0, electrostatic=False, repulsion=False),
    "charge": Config(rank=0, repulsion=False),
    "dispersion": Config(electrostatic=False, repulsion=False),
    "both": Config(repulsion=False),
    "full": Config(),
    "small": Config(width=16, rank=1, cutoff=3.5),
    "finite": Config(solver="finite"),
}


def inputs(root, ntrain, nvalid):
    manifest = read(root / "dataset_manifest.json")
    split = manifest["splits"]
    if set(split["train"]) & (set(split["valid"]) | set(split["test"])) or set(
        split["valid"]
    ) & set(split["test"]):
        raise ValueError("Split leakage")
    if split["train"] != manifest["energy_gauge"]["fitted_ids"]:
        raise ValueError("Invalid gauge")
    frames = {}
    for role, count in [("train", ntrain), ("valid", nvalid)]:
        path = root / "mace" / f"{role}.xyz"
        meta = manifest["files"]["mace"][role]
        if (
            not 1 <= count <= len(split[role])
            or meta["role"] != role
            or sha256(path) != HASHES[role]
            or meta["sha256"] != HASHES[role]
        ):
            raise ValueError(f"Invalid canonical {role} data")
        items = list(iread(path, index=slice(0, count), format="extxyz"))
        if [a.info["config_id"] for a in items] != split[role][:count] or len(
            items
        ) != count:
            raise ValueError("Frame mismatch")
        frames[role] = items
    offset = manifest["energy_gauge"]["offset_eV_per_atom"]
    if offset != -156.33728659747146:
        raise ValueError("Unexpected canonical energy shift")
    return frames, offset


def load_calculator(path, device="cpu", *, precision="fp64"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = LatentWater(Config(**state["config"]))
    model.load_state_dict(state["weights"])
    return LatentCalculator(
        model.inference_precision(precision).to(device), state["offset"]
    )


def errors(model, items, shift=0.0):
    e, f = [], []
    for g, energy, force in items:
        pred, grad, _ = model.predict(g)
        e.append((pred.detach() - energy) / len(force) + shift)
        f.append(grad - force)
    return torch.stack(e), torch.cat(f)


def metrics(model, items, shift):
    e, f = errors(model, items, shift)
    return dict(
        energy_meV_atom_rmse=float(1000 * e.square().mean().sqrt()),
        force_eV_A_rmse=float(f.square().mean().sqrt()),
        energy_meV_atom_mae=float(1000 * e.abs().mean()),
        force_eV_A_mae=float(f.abs().mean()),
    )


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(folder, config, frames, offset, device, epochs, aux=None):
    folder.mkdir(exist_ok=True)
    torch.manual_seed(37123)
    model = LatentWater(config).to(device)

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float64, device=device)

    def dataset(role):
        return [
            (
                graph(a, config, device),
                tensor(a.get_potential_energy()),
                tensor(a.arrays["force"]),
            )
            for a in frames[role]
        ]

    train = dataset("train")
    valid = dataset("valid")
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    checkpoint = folder / "resume.pt"
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
    for epoch in range(len(history), epochs):
        start = time.perf_counter()
        losses = []
        for index in np.random.default_rng(37123 + epoch).permutation(len(train)):
            g, target, forces = train[index]
            opt.zero_grad(set_to_none=True)
            e, f, _ = model.predict(g, training=True)
            loss = (f - forces).square().mean() + 4 * ((e - target) / len(f)) ** 2
            if aux is not None:
                ed, fd, _ = model.predict(g, component="dispersion", training=True)
                de, df = aux[index]
                loss = (
                    loss
                    + 100 * ((ed - tensor(de)) / len(f)) ** 2
                    + 10 * (fd - tensor(df)).square().mean()
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.detach())
        history.append(
            dict(
                epoch=epoch + 1,
                loss=float(torch.stack(losses).mean()),
                seconds=time.perf_counter() - start,
            )
        )
        if not np.isfinite(history[-1]["loss"]):
            raise FloatingPointError("Nonfinite training loss")
        print(folder.name, history[-1], flush=True)
        save(
            checkpoint,
            dict(
                weights=model.state_dict(), optimizer=opt.state_dict(), history=history
            ),
        )
    correction = -float(errors(model, train)[0].mean())
    path = folder / "model.pt"
    save(
        path,
        dict(
            config=asdict(config),
            weights=model.state_dict(),
            offset=offset + correction,
        ),
    )
    restored = load_calculator(path, device)
    validation = metrics(restored.model, valid, restored.offset - offset)
    if (
        abs(
            restored.get_potential_energy(frames["valid"][0])
            - float(model.predict(valid[0][0])[0].detach())
            - 192 * restored.offset
        )
        > 1e-8
    ):
        raise RuntimeError("Reload mismatch")
    write(
        folder / "fit.json",
        dict(
            history=history,
            offset=restored.offset,
            validation=validation,
            model=sha256(path),
            parameters=sum(p.numel() for p in model.parameters()),
        ),
    )
    return restored
