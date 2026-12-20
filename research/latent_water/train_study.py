"""Fixed-budget width and dispersion ablation with train-only offsets."""

import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent import Config, LatentWater, graph
from compact_mlff.latent.experiment import HASHES, inputs, load_calculator, save
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from common import ROOT
from decomposition import fields
from force_loss import force_loss

CASES = {"wide": (32, 0), "slim": (16, 0), "joint": (16, 1), "guided": (16, 1)}
SEEDS = (37123, 37124)
EPOCHS = 24


def dataset(cache, dev):
    protocol = read(cache / "protocol.json")
    if protocol["hashes"] != HASHES or protocol["scripts"][
        "decomposition.py"
    ] != sha256("decomposition.py"):
        raise ValueError("Response protocol changed")
    counts = [len(protocol["ids"][k]) for k in ("train", "valid")]
    frames, offset = inputs(ROOT / "data/normalized/water_v1", *counts)
    sets = {}
    for role, group in frames.items():
        records = []
        for num, a in enumerate(group):
            path = cache / f"{role}-{num}.pt"
            if read(path.with_suffix(".json"))["hash"] != sha256(path):
                raise ValueError("Response hash mismatch")
            data = torch.load(path, weights_only=True, map_location="cpu")
            if (
                data["id"] != a.info["config_id"]
                or data["id"] != protocol["ids"][role][num]
            ):
                raise ValueError("Response alignment error")
            x, cell, z, (i, j, s), _ = graph(a, Config())
            records.append(
                (
                    x,
                    cell,
                    z,
                    i,
                    j,
                    s,
                    data["response"],
                    x.new_tensor(a.get_potential_energy()),
                    torch.tensor(a.arrays["force"]),
                    x.new_tensor(data["d3e"]),
                    data["d3f"],
                )
            )
        capacity = max(len(row[3]) for row in records)
        padded = []
        for x, c, z, i, j, s, *rest in records:
            pad = capacity - len(i)
            if c[0].norm() <= 4.0:
                raise ValueError("Invalid padding image")
            zero = i.new_zeros(pad)
            padded.append(
                tuple(
                    t.to(dev)
                    for t in (
                        x,
                        c,
                        z,
                        torch.cat([i, zero]),
                        torch.cat([j, zero]),
                        torch.cat([s, s.new_tensor([[1, 0, 0]]).expand(pad, 3)]),
                        *rest,
                    )
                )
            )
        sets[role] = padded
    return sets, offset, frames


def residuals(model, row, training, guided):
    x, c, z, i, j, s, r, e, f, de, df = row
    x = x.detach().requires_grad_()
    parts = fields(model, x, c, z, (i, j, s), r)

    def residual(value, energy, forces):
        grad = torch.autograd.grad(
            value, x, create_graph=training, retain_graph=training or guided
        )[0]
        return (value - energy) / len(x), -grad - forces

    if hasattr(model, "bonds"):
        from compact_mlff.latent.model import distances

        parts[0] = parts[0] + model.bonds(z, *distances(x, c, (i, j, s)))
    er, fr = residual(sum(parts), e, f)
    if guided:
        return er, fr, *residual(parts[-1], de, df)
    return er, fr


def update(model, opt, row, guided, tail_weight=0.0, tail_fraction=0.05):
    opt.zero_grad(set_to_none=True)
    e, f, *aux = residuals(model, row, True, guided)
    loss = 16 * e.square() + force_loss(f, tail_weight, tail_fraction)
    if guided:
        de, df = aux
        loss = loss + 100 * de.square() + 20 * df.square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    opt.step()
    return loss.detach()


def score(model, rows):
    errors = [residuals(model, row, False, model.config.rank > 0) for row in rows]
    return [torch.stack([x.detach() for x in seq]) for seq in zip(*errors)]


def fit(
    folder,
    name,
    seed,
    sets,
    offset,
    dev,
    epochs,
    *,
    bond_kind=None,
    capacity=None,
    tail_weight=0.0,
    tail_fraction=0.05,
    curriculum=None,
    initial=None,
    learning_rate=0.004,
):
    width, rank = CASES[name]
    torch.manual_seed(seed)
    if initial is not None:
        from rich_water import initialize, restore

        model = initialize(capacity, initial).to(dev)
        reload_model = restore
    elif capacity == "hybrid":
        from hybrid import HybridWater, restore

        model = HybridWater().to(dev)
        reload_model = restore
    elif capacity is not None:
        from capacity import CapacityWater, restore

        model = CapacityWater(capacity).to(dev)
        reload_model = restore
    elif bond_kind is None:
        model = LatentWater(Config(width=width, rank=rank, repulsion=False)).to(dev)
        reload_model = load_calculator
    else:
        from bonding import BondWater, restore

        model = BondWater(bond_kind).to(dev)
        reload_model = restore
    cuda = dev == "cuda"
    lr = torch.tensor(learning_rate, device=dev, dtype=torch.float64)
    opt = torch.optim.Adam(model.parameters(), lr=lr, capturable=cuda, foreach=False)
    ckpt = folder / "resume.pt"
    folder.mkdir(exist_ok=True, parents=True)
    history = []
    schedule = (
        None if curriculum is None else curriculum.report(seed, epochs)["order_sha256"]
    )
    recipe = (
        capacity,
        sha256(initial) if initial is not None else None,
        learning_rate,
        epochs,
        seed,
    )
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=True, map_location=dev)
        if state.get("recipe") != recipe and ("recipe" in state or initial is not None):
            raise ValueError("Resume recipe mismatch")
        if state.get("force_loss", (0.0, 0.05)) != (tail_weight, tail_fraction):
            raise ValueError("Checkpoint force objective changed")
        if state.get("schedule") != schedule:
            raise ValueError("Checkpoint schedule changed")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        lr = opt.param_groups[0]["lr"]
        history = state["history"]
    train = sets["train"]
    buf = [t.clone() for t in train[0]]
    replay = None
    for epoch in range(len(history), epochs):
        start = time.perf_counter()
        lr.fill_(
            learning_rate
            * (0.3 if epoch >= epochs * 0.6 else 1)
            * (0.2 if epoch >= epochs * 0.85 else 1)
        )
        losses = []
        order = (
            np.random.default_rng(seed + epoch).permutation(len(train))
            if curriculum is None
            else curriculum.order(seed, epoch, epochs)
        )
        for k, idx in enumerate(order):
            for dst, src in zip(buf, train[idx]):
                dst.copy_(src)
            if cuda and replay is None and k >= 3:
                replay = torch.cuda.CUDAGraph()
                with torch.cuda.graph(replay, stream=torch.cuda.current_stream()):
                    value = update(
                        model, opt, buf, name == "guided", tail_weight, tail_fraction
                    )
            if replay is not None:
                replay.replay()
                losses.append(value.clone())
            else:
                losses.append(
                    update(
                        model, opt, buf, name == "guided", tail_weight, tail_fraction
                    )
                )
        loss = float(torch.stack(losses).mean())
        if not np.isfinite(loss):
            raise ValueError("Nonfinite loss")
        if int(next(iter(opt.state.values()))["step"].item()) != (epoch + 1) * len(
            train
        ):
            raise ValueError("Update count mismatch")
        history.append(
            dict(epoch=epoch + 1, loss=loss, seconds=time.perf_counter() - start)
        )
        if (
            initial is not None
            or epoch == 0
            or (epoch + 1) % 4 == 0
            or epoch + 1 == epochs
        ):
            print(folder, history[-1], flush=True)
            save(
                ckpt,
                dict(
                    weights=model.state_dict(),
                    optimizer=opt.state_dict(),
                    recipe=recipe,
                    force_loss=(tail_weight, tail_fraction),
                    schedule=schedule,
                    history=history,
                ),
            )
    if capacity is not None:
        # Force derivatives and D3 errors are unnecessary for the train-only gauge.
        from compact_mlff.latent.model import distances

        with torch.no_grad():
            err = []
            for x, c, z, i, j, s, response, e, *_ in train:
                edges = (i, j, s)
                energy = sum(fields(model, x, c, z, edges, response))
                energy += model.bonds(z, *distances(x, c, edges))
                err.append((energy - e) / len(x))
            correction = -float(torch.stack(err).mean())
    else:
        correction = -float(score(model, train)[0].mean())
    path = folder / "model.pt"
    save(
        path,
        dict(
            weights=model.state_dict(),
            config=asdict(model.config),
            offset=offset + correction,
            **({"capacity": capacity} if capacity else {}),
            **({"bond_kind": bond_kind} if bond_kind else {}),
        ),
    )
    calc = reload_model(path, dev)
    e, f, *aux = score(calc.model, sets["valid"])
    result = dict(
        history=history,
        model=sha256(path),
        parameters=sum(p.numel() for p in model.parameters()),
        correction=correction,
        energy_meV_atom=float((e + correction).square().mean().sqrt() * 1000),
        force_eV_A=float(f.square().mean().sqrt()),
        frame_force_rmse=f.square().mean((1, 2)).sqrt().tolist(),
    )
    if aux:
        result.update(
            d3_meV_atom=float(aux[0].square().mean().sqrt() * 1000),
            d3_force=float(aux[1].square().mean().sqrt()),
        )
    write(folder / "fit.json", result)


def study(cache, out, cpu):
    dev = "cpu" if cpu else "cuda"
    epochs = 1 if cpu else EPOCHS
    seeds = SEEDS[:1] if cpu else SEEDS
    sets, offset, _ = dataset(cache, dev)
    write(
        out / "protocol.json",
        dict(
            source=sha256(__file__),
            cache=sha256(cache / "protocol.json"),
            seeds=list(seeds),
            epochs=epochs,
            cases={k: list(v) for k, v in CASES.items()},
            device=dev,
        ),
    )
    for seed in seeds:
        for name in CASES:
            folder = out / f"{name}-{seed}"
            if not (folder / "fit.json").exists():
                fit(folder, name, seed, sets, offset, dev, epochs)
            if read(folder / "fit.json")["model"] != sha256(folder / "model.pt"):
                raise ValueError("Changed fit")
    write(out / "fits.json", {p.parent.name: sha256(p) for p in out.glob("*/fit.json")})


if __name__ == "__main__":
    cpu = "--cpu" in sys.argv
    with device(None if cpu else 0):
        args = [Path("runs") / s for s in sys.argv[1:3]]
        if cpu:
            study(*args, cpu)
        else:
            with torch.cuda.stream(torch.cuda.Stream()):
                study(*args, cpu)
