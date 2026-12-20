"""Matched LAMMPS MD using one full-list callback and FP64 CUDA graphs."""

import gc
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent import Config
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from accelerated import Engine
from common import ROOT
from hybrid import restore
from lammps_water import session

OUT = Path("runs/matched-md")
SIZES = {64: (1, 1, 1), 128: (2, 1, 1), 256: (2, 2, 1), 512: (2, 2, 2), 1024: (4, 2, 2)}
MODELS = ("hybrid", "cueq", "mace")
MACE = ROOT / "runs/research_mace_selected_001/water_validation_selected.model"
HYBRID = Path("runs/hybrid-37123/model.pt")


class MaceEngine(Engine):
    """Reuse the capture, edge replacement and replay semantics of Engine."""

    def __init__(self, model, frame, mode):
        x, self.cell, self.z, edges, _ = frame
        self.x = x.clone()
        self.edges = tuple(v.clone() for v in edges)
        self.model = model
        self.replay = None

    def _force(self, x, edges):
        i, j, s = edges
        shifts = s @ self.cell
        e, f = self.model.evaluate(
            dict(
                self.model.batch,
                positions=x.detach(),
                edge_index=torch.stack((i, j)),
                unit_shifts=s,
                shifts=shifts,
            )
        )
        return e.reshape(()), f, (x[j] - x[i] + shifts).norm(dim=1).amin()


class MaceAdapter:
    engine_factory = MaceEngine

    def __init__(self, atoms, cueq, offset):
        from mace.calculators import MACECalculator

        self.calc = MACECalculator(
            model_paths=str(MACE),
            device="cuda",
            default_dtype="float64",
            enable_cueq=cueq,
        )
        self.net = self.calc.models[0].eval().requires_grad_(False)
        self.config = Config(cutoff=float(self.calc.r_max))
        self.atoms = atoms.copy()
        self.batch = self.calc._atoms_to_batch(self.atoms).to_dict()
        self.offset = offset

    @property
    def model(self):
        return self

    def evaluate(self, batch):
        out = self.net(batch, training=False, compute_stress=False)
        return out["energy"].detach(), out["forces"].detach()

    def predict(self, g):
        # Independent unpadded MACE neighbor list from the current coordinates.
        a = self.atoms.copy()
        a.positions[:] = g[0].cpu().numpy()
        return *self.evaluate(self.calc._atoms_to_batch(a).to_dict()), None


def measure(folder, frame, arm, offset):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    calc = (
        restore(HYBRID, "cuda")
        if arm == "hybrid"
        else MaceAdapter(frame, arm == "cueq", offset)
    )
    with session(folder, "graph", 0.5, "cuda", calc, frame) as (lmp, force, _, _):

        def advance(n):
            lmp.command(f"run {n} pre no post no")
            torch.cuda.synchronize()
            if force.error:
                raise force.error

        initial = force.last.copy()
        advance(10)
        force.check()
        start = lmp.get_thermo("etotal")
        calls = force.calls
        rebuilds = force.rebuilds
        blocks = []
        drift = [0.0]
        temp = [lmp.get_thermo("temp")]
        torch.cuda.reset_peak_memory_stats()
        for k in range(20):
            tick = time.perf_counter()
            advance(100)
            blocks.append(time.perf_counter() - tick)
            drift.append(1000 * (lmp.get_thermo("etotal") - start) / len(frame))
            temp.append(lmp.get_thermo("temp"))
            if (
                force.calls - calls != 100 * (k + 1)
                or not np.isfinite([drift[-1], temp[-1]]).all()
            ):
                raise ValueError("Invalid trajectory")
        peak = torch.cuda.max_memory_allocated()
        force.check()
        seconds = sum(blocks)
        print(arm, len(frame), seconds, drift[-1], flush=True)
        return {
            "arm": arm,
            "atoms": len(frame),
            "cutoff": calc.model.config.cutoff,
            "steps": force.calls - calls,
            "capacity": force.capacity,
            "checks": force.checks,
            "rebuilds": force.rebuilds - rebuilds,
            "block_seconds": blocks,
            "seconds": seconds,
            "ms_step": seconds / 2,
            "ns_day": 43.2 / seconds,
            "peak_bytes": peak,
            "delta_meV_atom": drift,
            "temperature_K": temp,
            "slope_meV_atom_ps": float(np.polyfit(np.arange(21) * 0.025, drift, 1)[0]),
            "initial": initial.tolist(),
            "data": sha256(folder / "water.data"),
            "lammps": lmp.version(),
        }


def run(sizes):
    groups, offset = inputs(ROOT / "data/normalized/water_v1", 1, 1)
    a = groups["valid"][0]
    models = read(Path("evidence/rich/large.json"))["models"]
    for name, path in [("hybrid", HYBRID), ("mace", MACE)]:
        if sha256(path) != models[name]["rows"][0]["model"]:
            raise ValueError("Wrong model")
    for size in sizes:
        root = OUT / str(size)
        write(
            root / "protocol.json",
            {
                "frame": a.info["config_id"],
                "reps": SIZES[size],
                "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
                "gpu": torch.cuda.get_device_name(),
                "models": [sha256(HYBRID), sha256(MACE)],
                "versions": {
                    k: version(k)
                    for k in ("mace-torch", "cuequivariance", "torch", "torch-pme")
                },
                "sources": {
                    p: sha256(p)
                    for p in (
                        "matched_md.py",
                        "lammps_water.py",
                        "accelerated.py",
                        "hybrid.py",
                        "stencil.so",
                    )
                },
            },
        )
        box = a.repeat(SIZES[size])
        results = {}
        for arm in MODELS:
            folder = root / arm
            dest = folder / "result.json"
            if not dest.exists():
                if folder.exists():
                    folder.rename(root / f"interrupted-{arm}-{time.time_ns()}")
                print("Starting", size, arm, flush=True)
                write(dest, measure(folder, box, arm, offset))
            results[arm] = read(dest)
        if len({r["data"] for r in results.values()}) != 1:
            raise ValueError("Unmatched initial conditions")
        np.testing.assert_allclose(
            results["mace"]["initial"], results["cueq"]["initial"], atol=1e-7, rtol=0
        )
        write(
            root / "complete.json",
            {arm: sha256(root / arm / "result.json") for arm in MODELS},
        )


if __name__ == "__main__":
    with (
        device(int(os.environ["CUDA_VISIBLE_DEVICES"])),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(list(map(int, sys.argv[1:])))
