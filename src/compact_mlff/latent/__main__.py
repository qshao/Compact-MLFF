"""Run a fixed ablation matrix without opening the final evaluation file."""

import argparse
import importlib.metadata
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from ..data.split import sha256
from ..study.bundle import device
from ..study.storage import read, write
from .benchmark import benchmark
from .experiment import CASES, HASHES, fit, inputs, load_calculator


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    target = "cpu" if args.gpu is None else "cuda"
    frames, offset = inputs(args.data, args.train, args.valid)
    cases = dict(CASES)
    aux = None
    if args.d3:
        from ..physics.d3 import D3Physics

        aux = D3Physics()
        cases["guided"] = cases["full"]
    protocol = dict(
        sources={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
        splits={k: [a.info["config_id"] for a in v] for k, v in frames.items()},
        labels=HASHES,
        command=sys.argv,
        steps=args.steps,
        epochs=args.epochs,
        d3=aux.fingerprint() if aux else None,
        candidates={k: asdict(v) for k, v in cases.items()},
        versions={
            name: importlib.metadata.version(name)
            for name in ["torch", "torch-pme", "ase", "numpy"]
        },
        hardware=torch.cuda.get_device_name() if args.gpu is not None else "cpu",
    )
    write(out / "protocol.json", protocol)
    for name, config in cases.items():
        folder = out / name
        record = folder / "fit.json"
        if record.exists():
            if sha256(folder / "model.pt") != read(record)["model"]:
                raise ValueError("Changed checkpoint")
            calc = load_calculator(folder / "model.pt", target)
        else:
            labels = None
            if name == "guided":
                labels = [
                    (x.energy_eV, x.forces_eV_per_A)
                    for x in map(aux.evaluate, frames["train"])
                ]
            calc = fit(folder, config, frames, offset, target, args.epochs, labels)
        if not (folder / "benchmark.json").exists():
            result = benchmark(folder, calc, frames["valid"][0], args.steps)
            write(folder / "benchmark.json", result)
        print(name, read(record)["validation"], flush=True)
    write(
        out / "complete.json",
        dict(
            status="PARTIAL",
            engineering_only=True,
            peak_bytes=torch.cuda.max_memory_allocated()
            if args.gpu is not None
            else None,
            records={
                name: [
                    sha256(out / name / file) for file in ["fit.json", "benchmark.json"]
                ]
                for name in cases
            },
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gpu", type=int, choices=[1])
    p.add_argument("--d3", action="store_true")
    for name, default in [("train", 16), ("valid", 4), ("epochs", 5), ("steps", 5)]:
        p.add_argument("--" + name, default=default, type=int)
    args = p.parse_args()
    if min(args.steps, args.epochs) < 1:
        p.error("Positive epochs and steps required")
    with device(args.gpu):
        run(args)


if __name__ == "__main__":
    main()
