"""Matched 48-frame experiments. Use a separate checkpoint schema for the bond heads."""

import os
import sys
from pathlib import Path
import torch
from compact_mlff.data.split import sha256
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write
from train_study import SEEDS, EPOCHS, dataset, fit
from bonding import VARIANTS, BondWater
from compact_mlff.latent import graph
from compact_mlff.latent.model import distances
from decomposition import fields


def check(m, frame, row):
    g = graph(frame, m.config, m.centers.device)
    x, c, z, i, j, s, r, *_ = row
    x = x.detach().requires_grad_()
    e = sum(fields(m, x, c, z, (i, j, s), r)) + m.bonds(z, *distances(x, c, (i, j, s)))
    f = -torch.autograd.grad(e, x, create_graph=True)[0]
    direct, force, _ = m.predict(g, training=True)

    def grad(e, f):
        return torch.cat(
            [
                v.flatten()
                for v in torch.autograd.grad(
                    (e / len(x)).square() + f.square().mean(), tuple(m.parameters())
                )
            ]
        )

    err = [
        float(v.detach().abs().max())
        for v in (direct - e, force - f, grad(e, f) - grad(direct, force))
    ]
    if not all(v < 1e-8 for v in err):
        raise ValueError(err)
    return err


def run(out, cpu):
    target = "cpu" if cpu else "cuda"
    cache = Path("runs/cpu_pre" if cpu else "runs/responses")
    sets, offset, frames = dataset(cache, target)
    epochs = 1 if cpu else EPOCHS
    seeds = SEEDS[:1] if cpu else SEEDS
    write(
        out / "protocol.json",
        dict(
            cache=sha256(cache / "protocol.json"),
            seeds=list(seeds),
            epochs=epochs,
            sources={
                p: sha256(p)
                for p in [
                    "bonding.py",
                    "train_study.py",
                    "bond_fit.py",
                    "decomposition.py",
                ]
            },
            variants=list(VARIANTS),
            device=os.getenv("CUDA_VISIBLE_DEVICES"),
        ),
    )
    for kind in VARIANTS:
        torch.manual_seed(37123)
        if not (out / f"{kind}.json").exists():
            error = check(
                BondWater(kind).to(target), frames["train"][0], sets["train"][0]
            )
            write(out / f"{kind}.json", dict(parity=error))
    for seed in seeds:
        for kind in VARIANTS:
            folder = out / f"{kind}-{seed}"
            if not (folder / "fit.json").exists():
                fit(folder, "joint", seed, sets, offset, target, epochs, bond_kind=kind)
            if read(folder / "fit.json")["model"] != sha256(folder / "model.pt"):
                raise ValueError("Changed checkpoint")
    write(out / "fits.json", {p.parent.name: sha256(p) for p in out.glob("*/fit.json")})


if __name__ == "__main__":
    cpu = "--cpu" in sys.argv
    with device(None if cpu else int(os.environ["CUDA_VISIBLE_DEVICES"])):
        if cpu:
            run(Path("runs") / sys.argv[1], True)
        else:
            with torch.cuda.stream(torch.cuda.Stream()):
                run(Path("runs") / sys.argv[1], False)
