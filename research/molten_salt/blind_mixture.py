"""Score the sealed 50% LiCl interpolation case after freezing a pooled fit."""

import sys
from pathlib import Path

import numpy as np
import torch
from ase import units
from ase.io import read as load
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from dataset import errors
from ion_fit import restore
from ion_model import Ionic
from liquid import INPUT, TRIAL, screen, trajectory
from mixture_fit import DEST, SPEC, at
from mixtures import MultiCell
from qualify import evaluate
from salt_common import MPA, MPA_HASH, lease, others, read, sha256, write
from stages_qe import STUDY, bounds, label
from transfer_data import MIX, check_reference

NAME = "licl-050"
SEEDS = (9608, 9708)
TIMES = (11000, 13500, 16500, 19000)
BLIND = DEST / "blind"


def open_frozen():
    check_reference("licl-000")
    frozen = read(DEST / "freeze.json")
    report = read(DEST / "validation.json")
    if set(report) != set(MIX):
        raise ValueError("Missing development results")
    for f, digest in frozen["code"].items():
        if sha256(Path(__file__).with_name(f)) != digest:
            raise ValueError("Changed model code")
    for n in MIX:
        if sha256(STUDY / n / "train/dataset.json") != frozen["inputs"][n]:
            raise ValueError("Changed split")
    pooled = frozen["models"]["pooled"]
    if pooled["compositions"] != [0.0, 0.25, 0.75, 1.0]:
        raise ValueError("Not a blind case")
    write(
        BLIND / "opening.json",
        {
            "freeze": sha256(DEST / "freeze.json"),
            "validation": sha256(DEST / "validation.json"),
            "seeds": SEEDS,
            "steps": TIMES,
            "arm": "pooled",
            "source": sha256(__file__),
        },
    )
    return restore(at(pooled, 0.5), Ionic(SPEC))


def sample(seed, gpu, calc):
    root = INPUT / NAME / "8303"
    src = read(root / "manifest.json")
    if (
        src["split"] != "reserved_composition"
        or sha256(root / "cell.extxyz") != src["geometry_sha256"]
    ):
        raise ValueError("Not reserved")
    folder = TRIAL / NAME / str(seed)
    a = load(root / "cell.extxyz")
    write(
        folder / "protocol.json",
        {
            "seed": seed,
            "source": src,
            "model": MPA_HASH,
            "code": sha256(__file__),
            "dt": 1.0,
            "opening": sha256(BLIND / "opening.json"),
        },
    )
    rng = np.random.default_rng(seed)
    path = folder / "state.json"
    n = 0
    if path.exists():
        s = read(path)
        n = s["step"]
        a.positions[:] = s["x"]
        a.set_momenta(s["p"])
        rng.bit_generator.state = s["rng"]
    else:
        MaxwellBoltzmannDistribution(a, temperature_K=1800, rng=rng)
        Stationary(a)
    if n < 20000:
        m = MultiCell(a, calc, False)
        a.calc = m
        dyn = Langevin(
            a,
            units.fs,
            temperature_K=1800,
            friction=0.01 / units.fs,
            rng=rng,
            logfile=None,
        )
        while n < 20000:
            if others(gpu):
                raise SystemExit(75)
            rows = []
            for _ in range(10):
                dyn.set_temperature(
                    temperature_K=1800 - 700 * np.clip((n + 50 - 5000) / 2000, 0, 1)
                )
                dyn.run(50)
                n += 50
                T = float(a.get_temperature())
                if not 275 < T < 4950:
                    raise ValueError("Temperature excursion")
                rows.append(
                    {
                        "step": n,
                        "T": T,
                        "E": float(a.get_potential_energy()),
                        "F": a.get_forces().tolist(),
                        "length": float(a.cell[0, 0]),
                        "x": a.positions.tolist(),
                    }
                )
            if n in (500, 5000, 10000, 20000):
                m.check(a)
            write(folder / f"chunk-{n:05d}.json", rows, replace=True)
            write(
                path,
                {
                    "step": n,
                    "x": a.positions.tolist(),
                    "p": a.get_momenta().tolist(),
                    "rng": rng.bit_generator.state,
                },
                replace=True,
            )
            print(NAME, seed, n)
    if not screen(NAME, seed)["passed"]:
        raise ValueError("Reserved melt rejected")


def score(model, gpu):
    F = []
    E = []
    sources = {}
    for seed in SEEDS:
        _, a, rows, files = trajectory(NAME, seed)
        result = read(TRIAL / NAME / str(seed) / "screen.json")
        if result["source"] != files or not result["passed"]:
            raise ValueError("Invalid liquid")
        for t in TIMES:
            a.positions[:] = next(r["x"] for r in rows if r["step"] == t)
            a.wrap()
            key = f"{seed}-{t}"
            path = BLIND / key
            e, f = evaluate(model, a)
            r = label(a, path, bounds(NAME), gpu)
            E.append(1000 * (e - r["energy"]) / len(a))
            F.append(f - r["forces"])
            sources[key] = sha256(path / "result.json")
    df = np.array(F)
    z = np.array(a.get_chemical_symbols())
    rec = {
        "energy_meV_atom": float(np.mean(np.square(E)) ** 0.5),
        "all": errors(df),
        "species": {s: errors(df[:, z == s]) for s in np.unique(z)},
        "sources": sources,
        "opening": sha256(BLIND / "opening.json"),
    }
    write(BLIND / "result.json", rec)
    print(rec)


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    m = open_frozen()
    if sys.argv[2] == "sample":
        from mace.calculators import MACECalculator

        if sha256(MPA) != MPA_HASH:
            raise ValueError("Teacher")
        with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
            calc = MACECalculator(
                model_paths=str(MPA),
                device="cuda",
                default_dtype="float32",
                enable_cueq=True,
            )
            for seed in SEEDS:
                sample(seed, gpu, calc)
    elif sys.argv[2] == "score":
        score(m, gpu)
    else:
        raise ValueError("Invalid mode")
