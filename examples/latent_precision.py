"""Paired inference study for trained latent water models on one device."""

import argparse
import inspect
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from compact_mlff.data.split import sha256
from compact_mlff.latent import graph
from compact_mlff.latent.experiment import inputs, load_calculator
from compact_mlff.physics.water import infer_molecules
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

MODES = ("fp64", "neural32", "mesh32", "fp32")


def drift(calc, atoms):
    a = atoms.copy()
    topology = infer_molecules(a)
    MaxwellBoltzmannDistribution(a, temperature_K=300, rng=np.random.default_rng(37123))
    Stationary(a)
    a.calc = calc
    dyn = VelocityVerlet(a, timestep=0.25 * units.fs)
    initial = a.get_total_energy()
    de = []
    for _ in range(17):
        dyn.run(1)
        de.append(1000 * (a.get_total_energy() - initial) / len(a))
    return dict(
        drift=de,
        topology=topology == infer_molecules(a),
        temperature_K=a.get_temperature(),
    )


def compare(path, frames, target):
    calcs = {k: load_calculator(path, target, precision=k) for k in MODES}
    config = calcs["fp64"].model.config
    graphs = [graph(a, config, target) for a in frames]
    rows = {}
    for mode, calc in calcs.items():
        predictions = [
            [v.detach().cpu().double() for v in calc.model.predict(g, stress=True)]
            for g in graphs
        ]
        if mode == "fp64":
            ref = predictions
        diff = [
            torch.stack([x[i] - y[i] for x, y in zip(predictions, ref)])
            for i in range(3)
        ]
        row = dict(
            energy_max_meV_atom=1000 * float(diff[0].abs().max()) / len(frames[0]),
            force_max=float(diff[1].abs().max()),
            force_rmse=float(diff[1].square().mean().sqrt()),
            stress_max=float(diff[2].abs().max()),
            ms=[],
        )
        if not np.isfinite(list(row.values())[:-1]).all():
            raise ValueError("Nonfinite prediction")
        rows[mode] = row
        for _ in range(3):
            calc.model.predict(graphs[0])
    for trial in range(8):
        for mode in MODES[:: 1 if trial % 2 == 0 else -1]:
            model = calcs[mode].model
            if target == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(5):
                model.predict(graphs[0])
            if target == "cuda":
                torch.cuda.synchronize()
            rows[mode]["ms"].append((perf_counter() - start) * 200)
    for mode in MODES:
        rows[mode].update(drift(calcs[mode], frames[0]))
        print(
            path.parent.name,
            mode,
            np.median(rows[mode]["ms"]),
            rows[mode]["force_max"],
            flush=True,
        )
    return rows


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    frames = inputs(args.data, 1, 4)[0]["valid"]
    keys = ["local", "charge", "dispersion", "both", "full"]
    records = read(args.study / "complete.json")["records"]
    hashes = {
        k: read(args.study / k / "fit.json", records[k][0])["model"] for k in keys
    }
    write(
        args.output / "protocol.json",
        dict(
            models=hashes,
            frames=[a.info["config_id"] for a in frames],
            script=sha256(__file__),
            gpu=None if args.cpu else torch.cuda.get_device_name(),
            physical_gpu=None if args.cpu else args.gpu,
            torch=str(torch.__version__),
            source={
                p.name: sha256(p)
                for p in Path(inspect.getfile(graph)).parent.glob("*.py")
            },
        ),
    )
    for name in keys:
        path = args.study / name / "model.pt"
        if sha256(path) != hashes[name]:
            raise ValueError("Model changed")
        out = args.output / (name + ".json")
        if not out.exists():
            write(out, compare(path, frames, "cpu" if args.cpu else "cuda"))
    write(
        args.output / "complete.json",
        {k: sha256(args.output / (k + ".json")) for k in keys},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "study", "output"]:
        p.add_argument(key, type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--gpu", type=int, choices=(0, 1), default=1)
    args = p.parse_args()
    with device(None if args.cpu else args.gpu):
        run(args)
