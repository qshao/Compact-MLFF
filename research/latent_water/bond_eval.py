"""Development-frame checks, synthetic geometry scans and matched LAMMPS trajectories."""

import os
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from compact_mlff.data.split import sha256
from compact_mlff.latent import graph
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from accelerated import Engine
from bonding import restore
from common import ROOT
from trajectory_study import trajectory, validate


def geometry(r, transfer):
    t = np.deg2rad(104.5)
    pos = [[0, 0, 0], [r, 0, 0], [0.97 * np.cos(t), 0.97 * np.sin(t), 0]]
    if transfer:
        pos.extend([[2.8, 0, 0], [3.4, 0.75, 0], [3.4, -0.75, 0]])
    return Atoms(
        "OHHOHH" if transfer else "OHH",
        positions=np.array(pos) + 4,
        cell=[12.5] * 3,
        pbc=True,
    )


def scan(m, transfer):
    axis = (
        np.linspace(0.97, 1.83, 45)
        if transfer
        else np.unique(np.r_[np.linspace(0.70, 4.5, 77), 0.97, 1.05, 1.55, 2.1, 4.0])
    )
    axis = np.unique(np.round(axis, 9))

    def point(r):
        g = graph(geometry(r, transfer), m.config, "cuda")
        x, cell, z, edges, _ = g
        x = x.requires_grad_()
        parts = m(x, cell, z, edges, None)
        e = sum(parts.values())
        import torch

        f = -torch.autograd.grad(e, x)[0][1, 0]
        return [float(e.detach()), float(f), float(parts["bond"].detach())]

    values = np.array([point(r) for r in axis])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scan")
    reverse = max(
        float(np.abs(values[k] - point(axis[k])).max())
        for k in range(len(axis) - 1, -1, -5)
    )
    fd = []
    for r in (
        [1.17, 1.4, 1.67] if transfer else [0.8, 0.97, 1.05, 1.2, 1.55, 2.1, 2.6, 4.0]
    ):
        h = 1.0e-5
        fd.append(abs(point(r)[1] + (point(r + h)[0] - point(r - h)[0]) / (2 * h)))
    if reverse > 1e-8 or max(fd) > 2e-6:
        raise ValueError((reverse, fd))
    values[:, 0] -= values[np.argmin(abs(axis - 0.97)), 0]
    return dict(
        kind="SYNTHETIC_TEST_ONLY",
        r_A=axis.tolist(),
        delta_eV=values[:, 0].tolist(),
        force_eV_A=values[:, 1].tolist(),
        bond_eV=values[:, 2].tolist(),
        max_fd=max(fd),
        reverse_error=reverse,
    )


def run(fits, out):
    data, offset = inputs(ROOT / "data/normalized/water_v1", 48, 12)
    frames = data["valid"]
    hashes = read(fits / "fits.json")
    if len(hashes) != 6:
        raise ValueError("Expect six fits")
    write(
        out / "protocol.json",
        dict(
            fits=hashes,
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            scripts={
                p: sha256(p)
                for p in (
                    "bond_eval.py",
                    "bonding.py",
                    "accelerated.py",
                    "trajectory_study.py",
                    "lammps_water.py",
                )
            },
        ),
    )
    for key in sorted(hashes):
        path = fits / key / "model.pt"
        fit = read(fits / key / "fit.json", hashes[key])
        if sha256(path) != fit["model"]:
            raise ValueError("Changed model")
        calc = restore(path, "cuda")
        dest = out / key
        if not (dest / "checks.json").exists():
            scores = validate(calc, frames, fit, offset)
            g = graph(frames[0], calc.model.config, "cuda")
            m = calc.model
            e, f, _ = m.predict(g)
            engine = Engine(m, g, "native")
            engine.capture()
            y, z = engine.evaluate(g)
            err = [float((e.detach() - y).abs()), float((f - z).abs().max())]
            if not all(x < 1.0e-8 for x in err):
                raise ValueError(err)
            write(
                dest / "checks.json",
                dict(
                    scores=scores,
                    parity=err,
                    stretch=scan(m, False),
                    transfer=scan(m, True),
                ),
            )
            print("checks", key, scores, flush=True)
    for key in sorted(hashes):
        calc = restore(fits / key / "model.pt", "cuda")
        for index in (0, 7):
            folder = out / key / str(index)
            if (folder / "result.json").exists():
                continue
            if folder.exists():
                folder.rename(folder.with_name(f"interrupted-{index}-{time.time_ns()}"))
            row = trajectory(folder, calc, frames[index], 2000)
            write(folder / "result.json", row)
            print(
                key,
                index,
                row["steps"],
                row["failure"],
                row["samples"][-1:],
                flush=True,
            )
    write(
        out / "complete.json",
        {
            str(p.relative_to(out)): sha256(p)
            for k in hashes
            for p in (
                out / k / "checks.json",
                out / k / "0/result.json",
                out / k / "7/result.json",
            )
        },
    )


if __name__ == "__main__":
    with device(int(os.environ["CUDA_VISIBLE_DEVICES"])):
        run(Path("runs") / sys.argv[1], Path("runs") / sys.argv[2])
