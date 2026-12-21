"""Retrospective NaCl module by data factorial. No sealed evaluation."""

import shutil
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as load
from ion_fit import data, fit_arm, metrics
from ion_model import Ionic, graph
from sodium_stress import compress

from compact_mlff.study.storage import read, sha256, write

from .model import Contact, Hybrid, Modules

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "molten_salt/evidence/nacl"
RUNS = HERE.parents[1] / "runs"
OUT = RUNS / "hybrid_v2/nacl-pilot"
PRIOR = Contact(("Na", "Na"), 0.5, 5.0, 2.0, 2.55)
ARMS = {
    f"{basis}_{mode}_{suffix}": Modules(basis == "angular", p, mode)
    for basis in ("radial", "angular")
    for mode in ("local", "formal", "adaptive")
    for suffix, p in [("plain", None), ("guard", PRIOR)]
}
DROP = {
    "7401-19800",
    "7401-14500",
    "7402-11350",
    "7402-10650",
    "7403-19750",
    "7403-13750",
}
DISTANCES = (2.1, 1.92, 1.82)


def frames(role):
    expected = {"train": {"7401", "7402", "7403"}, "validation": {"7404"}}[role]
    path = PACKAGE / f"{role}.extxyz"
    if sha256(path) != read(PACKAGE / "manifest.json")["files"][path.name]:
        raise ValueError("Changed data")
    batch = load(path, ":")
    if {str(a.info["group_id"]) for a in batch} != expected or any(
        a.info["role"] != role
        or a.info["config_id"].split("-")[0] != str(a.info["group_id"])
        for a in batch
    ):
        raise ValueError("Invalid split")
    return batch


def contacts(batch, role):
    labels = read(HERE / f"{role}_contacts.json")
    for key in {"train": ["7402-13150", "7403-16750"], "validation": ["7404-14300"]}[
        role
    ]:
        parent = next(a for a in batch if a.info["config_id"] == key)
        for r in DISTANCES:
            b, i, j, u = compress(parent, r)
            name = f"{key}-{r}"
            rec = labels[name]
            b.info["config_id"] = name
            b.calc = SinglePointCalculator(
                b, energy=rec["energy"], forces=np.array(rec["forces"])
            )
            yield b, i, j, u


def correction(a, prior):
    x, c, z, i, j, s = graph(a)
    x.requires_grad_()
    r = (x[j] - x[i] + s @ c).norm(dim=1)
    e = prior.energy(r, z, i, j, BASE.species)
    return np.r_[e.item(), -torch.autograd.grad(e, x)[0].numpy().ravel()]


BASE = Ionic()


def designs(batch):
    cache = OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for a in batch:
        name = a.info["config_id"] + ".npz"
        old = RUNS / "molten_salt/nacl-001/ms2/cache" / name
        if old.exists() and not (cache / name).exists():
            shutil.copyfile(old, cache / name)
    X, y = data(batch, BASE, cache)
    delta = np.stack([correction(a, PRIOR) for a in batch])
    for name, m in ARMS.items():
        D = np.concatenate((X[:, :, : m.size(BASE)], X[:, :, -4:]), axis=2)
        if m.contact:
            if m.contact != PRIOR:
                raise ValueError("Unexpected contact")
            D[:, :, -4] += delta
        yield name, m, D, y


def run():
    batch = frames("train")
    targeted = [a for a in batch if a.info["config_id"] not in DROP] + [
        a for a, *_ in contacts(batch, "train")
    ]
    fits = {}
    for dataset, train in [("ordinary", batch), ("targeted", targeted)]:
        if len(train) != 40:
            raise ValueError("Budget changed")
        groups = np.array([a.info["group_id"] for a in train])
        fits[dataset] = {}
        for name, m, X, y in designs(train):
            fits[dataset][name] = fit_arm(
                X, y, groups, m.electrostatics, SimpleNamespace(width=m.size(BASE))
            )
    selected = {k: min(v, key=lambda n: v[n]["cv_loss"]) for k, v in fits.items()}
    write(
        OUT / "freeze.json",
        {
            "fits": fits,
            "selected": selected,
            "modules": {k: asdict(v) for k, v in ARMS.items()},
            "sources": {
                p.name: sha256(p)
                for p in [
                    HERE / "pilot.py",
                    HERE / "model.py",
                    HERE / "train_contacts.json",
                    PACKAGE / "train.extxyz",
                    HERE.parent / "molten_salt/ion_model.py",
                    HERE.parent / "molten_salt/ion_fit.py",
                ]
            },
        },
    )
    valid = frames("validation")
    probes = list(contacts(valid, "validation"))
    results = {}
    for name, m, X, y in designs(valid):
        for dataset, records in fits.items():
            fit = records[name]
            model = Hybrid(m, fit)
            report = metrics(valid, X, y, fit)
            stress = []
            for (b, i, j, u), r in zip(probes, DISTANCES, strict=True):
                f = model.predict(graph(b))[1].numpy()
                g = b.get_forces()
                stress.append(
                    {
                        "r": r,
                        "qe": float((g[j] - g[i]) @ u / 2),
                        "pred": float((f[j] - f[i]) @ u / 2),
                        "max_vector": float(np.linalg.norm(f - g, axis=1).max()),
                    }
                )
            results.setdefault(dataset, {})[name] = {
                "validation": report,
                "stress": stress,
            }
    write(
        OUT / "results.json",
        {
            "selected": selected,
            "results": results,
            "freeze": sha256(OUT / "freeze.json"),
            "validation": sha256(PACKAGE / "validation.extxyz"),
            "contacts": sha256(HERE / "validation_contacts.json"),
        },
    )
    print(selected)


if __name__ == "__main__":
    run()
