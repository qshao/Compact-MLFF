"""Portable research checkpoint and split-safe example for the NaCl pilot."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from ase.io import read as load

from ion_model import Ionic, graph

PACKAGE = Path(__file__).resolve().parent / "evidence/nacl"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def retrieve(root=PACKAGE):
    manifest = json.loads((root / "manifest.json").read_text())
    if digest(Path(__file__).with_name("ion_model.py")) != manifest["implementation"]:
        raise ValueError("Changed implementation")
    for k, v in manifest["files"].items():
        if digest(root / k) != v:
            raise ValueError("Changed file " + k)
    fit = json.loads((root / "local.json").read_text())
    if fit["arm"] != "local":
        raise ValueError("Expected local checkpoint")
    model = Ionic()
    model.mode = "local"
    model.coeff.copy_(torch.tensor(fit["weights"], dtype=torch.float64))
    model.offset = float(fit["offset"])
    return model


def predict(a, model):
    if (
        set(a.numbers) != {11, 17}
        or not a.pbc.all()
        or min(a.cell.lengths()) < 11.6
        or not a.cell.orthorhombic
    ):
        raise ValueError("Expected periodic orthorhombic NaCl")
    density = a.get_masses().sum() / a.get_volume() / 0.602214076
    if not 1.40 <= density <= 1.63:
        raise ValueError("Outside pilot density")
    e, f = model.predict(graph(a))
    if not (torch.isfinite(f).all() and torch.isfinite(e)):
        raise ValueError("Nonfinite prediction")
    return float(e), f.numpy()


def build():
    import shutil

    from ion_fit import FOLDER
    from salt_common import OUT, read, write

    freeze = read(FOLDER / "freeze.json")
    if not freeze["passed"] or freeze["arm"] != "local":
        raise ValueError("No qualifying local checkpoint")
    PACKAGE.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in [
        OUT / "train.extxyz",
        OUT / "validation.extxyz",
        OUT / "dataset.json",
        *(
            FOLDER / k
            for k in (
                "local.json",
                "formal.json",
                "adaptive.json",
                "dispersion.json",
                "freeze.json",
                "selection.json",
                "validation.json",
                "timestep.json",
                "rdf.json",
            )
        ),
    ]:
        dest = PACKAGE / p.name
        if dest.exists() and digest(dest) != digest(p):
            raise ValueError("Changed release")
        if not dest.exists():
            shutil.copyfile(p, dest)
        files[p.name] = digest(p)
    write(
        PACKAGE / "manifest.json",
        {
            "files": files,
            "implementation": freeze["code"],
            "status": "research screening only",
            "units": ["eV", "angstrom", "eV/angstrom"],
            "training_melts": [7401, 7402, 7403],
            "validation_melts": [7404],
        },
    )
    model = retrieve()
    a = load(PACKAGE / "train.extxyz", 0)
    e, f = predict(a, model)
    write(
        PACKAGE / "example.json", {"id": a.info["config_id"], "eV": e, "F": f.tolist()}
    )


def example():
    model = retrieve()
    a = load(PACKAGE / "train.extxyz", 0)
    ref = json.loads((PACKAGE / "example.json").read_text())
    e, f = predict(a, model)
    np.testing.assert_allclose(e, ref["eV"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(f, ref["F"], rtol=0, atol=1e-7)
    print(
        a.info["config_id"], e, "eV, max force", np.linalg.norm(f, axis=1).max(), "eV/A"
    )


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    example()
