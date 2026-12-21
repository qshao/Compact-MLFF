"""Locked BMIM–TFSI pairing evaluation with an additive training-only energy origin."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from dataset import errors
from dispatch import wait
from liquid import INPUT, material_paths, trajectory
from molecule_model import Molecular
from pipeline import task
from prepack import prepare
from salt_common import read, sha256, write
from salts import MATERIALS
from solvent import source
from solvent_fit import LIQUIDS
from stages_qe import INDEX, STUDY, bounds, label

NAME = "bmim-tfsi"
BASE = STUDY / "ms6"
DEST = BASE / "blind"
STEPS = (23000, 37000)


def origin(offsets):
    if set(offsets) != set(LIQUIDS):
        raise ValueError("Training pairings")
    v = {}
    for n in LIQUIDS:
        sizes = read(INPUT / n / "8306/manifest.json")["atoms"]
        v[n] = offsets[n] * sizes / MATERIALS[INDEX[n]].units
    return v["emim-tfsi"] + v["bmim-bf4"] - v["emim-bf4"]


def contract():
    fit = read(BASE / "freeze.json")
    if set(read(BASE / "validation.json")) != set(LIQUIDS) or fit["code"] != sha256(
        Path(__file__).with_name("molecule_model.py")
    ):
        raise ValueError("Incomplete freeze")
    for name in LIQUIDS:
        r = read(STUDY / name / "convergence/decision.json")
        if (
            not r["passed"]
            or r["spec"] != list(bounds(NAME))
            or sha256(STUDY / name / "train/dataset.json") != fit["datasets"][name]
        ):
            raise ValueError("Invalid source")
    return {
        "freeze": sha256(BASE / "freeze.json"),
        "validation": sha256(BASE / "validation.json"),
        "steps": list(STEPS),
        "offset_eV_pair": origin(fit["models"]["joint"]["offsets_eV_atom"]),
        "code": sha256(__file__),
        "name": NAME,
    }


def verify():
    if read(DEST / "opening.json") != contract():
        raise ValueError("Changed pairing protocol")


def start():
    write(DEST / "opening.json", contract())
    verify()
    path = INPUT / NAME / "8406/manifest.json"
    if not path.exists():
        subprocess.run(
            [
                os.getenv("DES_PYTHON", sys.executable),
                "-c",
                "from liquid import INPUT; from salts import build,MATERIALS; build(MATERIALS[5],8406,INPUT)",
            ],
            check=True,
        )
    for i, j in ((8306, 8706), (8406, 8806)):
        if not (INPUT / NAME / str(j) / "manifest.json").exists():
            prepare(NAME, i, j)


def score(gpu):
    verify()
    fit = read(BASE / "freeze.json")["models"]["joint"]
    b = contract()["offset_eV_pair"]
    F = []
    E = []
    sources = {}
    for seed in (9405, 9505):
        mat, a, meta, top = source(NAME, seed)
        _, _, rows, files = trajectory(NAME, seed)
        decision = read(material_paths(NAME, seed)[1] / "screen.json")
        if not decision["passed"] or decision["source"] != files:
            raise ValueError("Blind screening failed")
        model = Molecular(a, meta)
        model.w[:] = torch.tensor(fit["weights"], dtype=torch.double)
        for t in STEPS:
            a.positions[:] = next(r["x"] for r in rows if r["step"] == t)
            top.check(a.positions)
            a.wrap()
            e, f = model.predict(a)
            folder = DEST / f"{seed}-{t}"
            rec = label(a, folder, bounds(NAME), gpu)
            E.append((e + b * mat.units - rec["energy"]) * 1000 / len(a))
            F.append(f - rec["forces"])
            sources[folder.name] = sha256(folder / "result.json")
    d = np.stack(F)
    z = np.array(a.get_chemical_symbols())
    out = {
        "energy_meV_atom": float(np.sqrt(np.mean(np.square(E)))),
        "all": errors(d),
        "species": {s: errors(d[:, z == s]) for s in np.unique(z)},
        "sources": sources,
        "opening": sha256(DEST / "opening.json"),
    }
    write(DEST / "result.json", out)
    print(out)


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    wait([BASE / "validation.json"], 24)
    start()
    task(gpu, "solvent", 40000, NAME, mace=True)
    task(gpu, "solvent_screen", NAME)
    score(gpu)
