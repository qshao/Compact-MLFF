"""Matched FP64 fixed-neighbor energy and force timing with graph freshness checks."""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent import graph
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from accelerated import Engine
from capacity_study import timed
from common import ROOT


def compare_outputs(answer, reference):
    delta = [
        float((a.detach().reshape_as(b) - b.detach()).abs().max())
        for a, b in zip(answer, reference, strict=True)
    ]
    if not all(v < 1e-7 for v in delta):
        raise ValueError(f"Parity error {delta}")
    return delta


def mace_step(atom, idx, cueq, offset):
    from mace.calculators import MACECalculator

    ref = read("evidence/capacity/archives.json")["models"]["mace"]
    path = ROOT / "runs/research_mace_selected_001/water_validation_selected.model"
    predictions = ROOT / "runs/research_mace_verified_001_validation/predictions.npz"
    if sha256(path) != ref["model"] or sha256(predictions) != ref["source"]:
        raise ValueError("MACE archive mismatch")
    calc = MACECalculator(
        model_paths=str(path), device="cuda", default_dtype="float64", enable_cueq=cueq
    )
    model = calc.models[0].eval().requires_grad_(False)
    batch = calc._atoms_to_batch(atom).to_dict()
    x = batch["positions"].detach().clone()

    def step(pos):
        out = model(
            dict(batch, positions=pos.detach()), training=False, compute_stress=False
        )
        return out["energy"].detach(), out["forces"].detach()

    with np.load(predictions, allow_pickle=False) as data:
        if data["ids"][idx] != atom.info["config_id"]:
            raise ValueError("Frame mismatch")
        base_forces = data["forces_eV_per_A"][idx]
        copies, remainder = divmod(len(atom), len(base_forces))
        if remainder or not copies:
            raise ValueError("Invalid replicated frame")
        expected = (
            x.new_tensor(copies * data["energy_eV"][idx] - len(atom) * offset),
            x.new_tensor(np.tile(base_forces, (copies, 1))),
        )
    err = compare_outputs(step(x), expected)
    return x, step, err, ref["model"], len(batch["edge_index"][0])


def compact_step(atom, name, seed):
    if name == "hybrid":
        from hybrid import restore

        base = Path(f"runs/hybrid-{seed}")
    else:
        from capacity import restore

        base = Path(f"runs/capacity{seed - 37123}/{name}-{seed}")
    path = base / "model.pt"
    digest = sha256(path)
    if read(base / "fit.json")["model"] != digest:
        raise ValueError("Model checksum mismatch")
    model = restore(path, "cuda").model.requires_grad_(False)
    g = graph(atom, model.config, "cuda")
    engine = Engine(model, g, "native")

    def step(pos):
        return engine._force(pos, engine.edges)[:2]

    err = compare_outputs(step(g[0]), model.predict(g)[:2])
    return g[0], step, err, digest, len(g[3][0])


def checked_time(step):
    for phase in ("before", "after"):
        pids = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                os.environ["CUDA_VISIBLE_DEVICES"],
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            text=True,
        ).split()
        if set(pids) != {str(os.getpid())}:
            print("Discarding timing due to contention", phase, pids, flush=True)
            raise SystemExit(75)
        if phase == "before":
            values = timed(step)
    return values


def measure(atom, idx, name, seed, offset):
    x, step, err, digest, edges = (
        mace_step(atom, idx, name == "cueq", offset)
        if name in ("mace", "cueq")
        else compact_step(atom, name, seed)
    )
    if x.dtype != torch.float64:
        raise ValueError("Expected FP64")
    moved = x.clone()
    moved[0, 0] += 1e-4
    expected = step(moved)
    baseline = step(x)
    if float((expected[1] - baseline[1]).abs().max()) < 1e-7:
        raise ValueError("No response to coordinate change")
    buf = x.clone()

    def eager():
        buf.copy_(x)
        return step(buf)

    result = {
        "model": digest,
        "id": atom.info["config_id"],
        "edges": edges,
        "reference_error": err,
        "eager_ms": checked_time(eager),
    }
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
        output = step(buf)

    def replay(pos=x):
        buf.copy_(pos)
        capture.replay()
        return output

    result["moved_error"] = compare_outputs(replay(moved), expected)
    result["reset_error"] = compare_outputs(replay(), baseline)
    result["replay_ms"] = checked_time(replay)
    return result


def run(directory, names, seed, repeat=(1, 1, 1)):
    write(
        directory / "protocol.json",
        {
            "script": sha256(__file__),
            "dependencies": {
                p: sha256(p)
                for p in (
                    "hybrid.py",
                    "capacity.py",
                    "accelerated.py",
                    "stencil.so",
                    "capacity_study.py",
                    "physical_moe.py",
                )
            },
            "models": names,
            "repeat": repeat,
            "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
            "gpu": torch.cuda.get_device_name(),
            "seed": seed,
            "versions": {
                p: version(p)
                for p in [
                    "torch",
                    "torch-pme",
                    "mace-torch",
                    "cuequivariance",
                    "cuequivariance-torch",
                    "cuequivariance-ops-torch-cu12",
                ]
            },
        },
    )
    groups, offset = inputs(ROOT / "data/normalized/water_v1", 1, 8)
    frames = groups["valid"]
    for name in names:
        for idx in (0, 7):
            dest = directory / f"{name}-{idx}.json"
            if dest.exists():
                continue
            print("Starting", name, idx, flush=True)
            box = frames[idx].repeat(repeat)
            torch.cuda.reset_peak_memory_stats()
            result = measure(box, idx, name, seed, offset)
            result["atoms"] = len(box)
            result["peak_bytes"] = torch.cuda.max_memory_allocated()
            write(dest, result)
            print(name, idx, result, flush=True)


if __name__ == "__main__":
    with (
        device(int(os.environ["CUDA_VISIBLE_DEVICES"])),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        names = sys.argv[3:]
        large = names[0] == "--1024"
        run(
            Path("runs") / sys.argv[1],
            names[1:] if large else names,
            int(sys.argv[2]),
            (4, 2, 2) if large else (1, 1, 1),
        )
