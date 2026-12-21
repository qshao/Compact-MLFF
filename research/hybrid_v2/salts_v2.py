"""MS3/MS4 development replay. Never use blind compositions or confirmation labels."""

import shutil
from pathlib import Path

import numpy as np
import torch
from ase.io import read as load
from dataset import errors
from ion_fit import base, data, fit_arm
from ion_model import Ionic, graph
from mg_response import ALPHA
from mg_response import SPEC as MG
from mixture_fit import SPEC as MIX_SPEC
from mixture_fit import at, fraction, regression
from polarization import COULOMB, Induction
from transfer_data import INDEX, MIX

from compact_mlff.study.storage import read, sha256, write

from .model import Hybrid, Modules

HERE = Path(__file__).resolve().parent
SALT = HERE.parent / "molten_salt"
RUNS = HERE.parents[1] / "runs"
OUT = RUNS / "hybrid_v2/inorganic"
SPECS = {3: MIX_SPEC, 4: MG}
STEPS = {"direct": 0, "two": 2, "three": 3}


def batch(stage, role):
    seed = {"train": 9400, "validation": 9500}[role]
    root = SALT / "evidence" / f"ms{stage}"
    manifest = read(root / "manifest.json")
    names = {3: MIX, 4: ("mgcl2",)}[stage]
    result = []
    for name in names:
        folder = f"{name}/{role}"
        meta = read(
            root / folder / "dataset.json", manifest["files"][folder + "/dataset.json"]
        )
        path = root / folder / "data.extxyz"
        if (
            manifest["blind_labels"]
            or sha256(path) != meta["file"]
            or meta["file"] != manifest["files"][folder + "/data.extxyz"]
        ):
            raise ValueError("Invalid bundle")
        frames = load(path, ":")
        if len(frames) != manifest["counts"][folder] or len(
            {a.info["config_id"] for a in frames}
        ) != len(frames):
            raise ValueError("Frame count")
        for i, a in enumerate(frames):
            d = a.info
            if (
                d["system"] != name
                or d["role"] != role
                or d["group_id"] != seed + INDEX[name]
                or d["config_id"] not in meta["records"]
            ):
                raise ValueError("Invalid split")
            if stage == 3 and fraction([a])[0] != int(name[-3:]) / 100:
                raise ValueError("Invalid mixture")
            if stage == 4:
                if d["variant"] != ("original", "outer")[i % 2]:
                    raise ValueError("Pair order")
                if i % 2:
                    p = frames[i - 1]
                    mask = p.get_all_distances(mic=True)[d["site"]] <= 4
                    if (
                        d["site"] != p.info["site"]
                        or d["config_id"].rsplit("-", 1)[0]
                        != p.info["config_id"].rsplit("-", 1)[0]
                        or not np.array_equal(p.positions[mask], a.positions[mask])
                    ):
                        raise ValueError("Pair mismatch")
        result.extend(frames)
    return result


class Polar(Hybrid):
    def __init__(self, modules, fit, cell):
        super().__init__(modules, fit, species=MG)
        self.steps = STEPS[fit["induction"]]
        self.register_buffer("cell", cell.clone())
        self.solver = Induction(cell, limit=10)

    def terms(self, x, c, z, i, j, s):
        if not torch.equal(c, self.cell):
            raise ValueError("Fixed cell only")
        t = super().terms(x, c, z, i, j, s)
        t["induction"] = induce(self.solver, x, z, self.steps)
        return t


def induce(solver, x, z, steps):
    q = x.new_tensor(MG.charge)[z]
    alpha = x.new_tensor(ALPHA)[z]
    if steps:
        return solver(x, q, alpha, steps)[0]
    field, _ = solver.terms(x, q, alpha)
    return -0.5 * COULOMB * (field.square().sum(1) * alpha).sum()


def correction(a, steps):
    x, c, z, *_ = graph(a, MG)
    x.requires_grad_()
    e = induce(Induction(c, limit=10), x, z, steps)
    return np.r_[e.item(), -torch.autograd.grad(e, x)[0].numpy().ravel()]


def pooled(X, y, x, mode):
    # MS3 regression subtracts the formal term internally. Replace it algebraically.
    candidates = []
    for t in (0.0, -0.075, 0.075) if mode == "adaptive" else (0.0,):
        target = y + (base(X, "formal", 0) - base(X, mode, t))
        k = X.shape[-1] - 4
        for ridge in (0.001, 0.01, 0.1):
            scores = []
            for g in np.unique(x):
                test = x == g
                p = regression(X[~test], target[~test], x[~test], k, ridge)
                d = X[test, :, :k] @ p["weights"] + base(X[test], mode, t) - y[test]
                n = (y.shape[1] - 1) // 3
                d[:, 0] += n * at(p, g)["offset"]
                scores.append(
                    float(np.mean(d[:, 1:] ** 2) + 16 * np.mean((d[:, 0] / n) ** 2))
                )
            fit = regression(X, target, x, k, ridge)
            fit.update(
                arm=mode, response=t, cv_loss=float(np.mean(scores)), fold_loss=scores
            )
            candidates.append(fit)
    return min(candidates, key=lambda p: p["cv_loss"]), candidates[1]


def train(stage):
    frames = batch(stage, "train")
    m = Ionic(SPECS[stage])
    cache = OUT / f"cache{stage}"
    cache.mkdir(parents=True, exist_ok=True)
    old = (
        RUNS
        / "molten_salt/reference-001"
        / ("ms3" if stage == 3 else "mgcl2/response")
        / "cache"
    )
    for a in frames:
        name = a.info["config_id"] + ".npz"
        if (old / name).exists() and not (cache / name).exists():
            shutil.copyfile(old / name, cache / name)
    X, y = data(frames, m, cache)
    targets = {mode: y for mode in ("local", "formal", "adaptive")}
    if stage == 4:
        for name, steps in STEPS.items():
            targets[name] = y - np.stack([correction(a, steps) for a in frames])
    fits = {}
    for angular in (False, True):
        k = Modules(angular).size(m)
        D = np.concatenate([X[:, :, :k], X[:, :, -4:]], axis=2)
        for name, target in targets.items():
            mode = "formal" if name in STEPS else name
            if stage == 3:
                fit, control = pooled(D, target, fraction(frames), mode)
                if angular and mode == "formal":
                    fits["original"] = {**control, "angular": True}
            else:
                from types import SimpleNamespace

                fit = fit_arm(
                    D,
                    target,
                    np.arange(len(frames)) // 2,
                    mode,
                    SimpleNamespace(width=k),
                )
                if name in STEPS:
                    fit["induction"] = name
            fits[("angular_" if angular else "radial_") + name] = {
                **fit,
                "angular": angular,
            }
    return {
        "fits": fits,
        "selected": min(
            (k for k in fits if k != "original"), key=lambda k: fits[k]["cv_loss"]
        ),
    }


def restore(stage, fit, a):
    config = Modules(fit["angular"], None, fit["arm"])
    if stage == 3:
        fit = at(fit, fraction([a])[0])
    if "induction" in fit:
        return Polar(config, fit, graph(a, MG)[1])
    return Hybrid(config, fit, species=SPECS[stage])


def score(stage, fit, frames):
    m = restore(stage, fit, frames[0])
    de, df = [], []
    for a in frames:
        e, f = m.predict(graph(a, SPECS[stage]))
        de.append((e.item() - a.get_potential_energy()) / len(a))
        df.append(f.numpy() - a.get_forces())
    df = np.array(df)
    z = np.array([a.get_chemical_symbols() for a in frames])
    stats = errors(df)
    energy = float(1000 * np.sqrt(np.mean(np.square(de))))
    result = {
        "energy_meV_atom": energy,
        "all": stats,
        "species": {str(s): errors(df[z == s]) for s in np.unique(z)},
        "accuracy": energy <= 5
        and stats["rmse"] <= 0.1
        and stats["p95"] <= 0.35
        and stats["max"] <= 0.8,
    }
    if stage == 4:
        delta = [
            d[a.info["site"]]
            for d, a in zip(df[1::2] - df[::2], frames[::2], strict=True)
        ]
        result["pair_vector_rmse"] = float(
            np.sqrt(np.mean(np.sum(np.square(delta), axis=1)))
        )
    return result


def evaluate(stage, record):
    valid = batch(stage, "validation")
    systems = sorted({a.info["system"] for a in valid})
    return {
        k: {
            s: score(stage, p, [a for a in valid if a.info["system"] == s])
            for s in systems
        }
        for k, p in record["fits"].items()
    }


def run():
    frozen = {str(s): train(s) for s in SPECS}
    frozen["inputs"] = {
        str(p.relative_to(HERE.parent)): sha256(p)
        for p in [
            HERE / "salts_v2.py",
            HERE / "model.py",
            HERE / "SALT_PROTOCOL.md",
            *[SALT / f"evidence/ms{s}/manifest.json" for s in SPECS],
            *[
                SALT / f"{k}.py"
                for k in (
                    "ion_model",
                    "ion_fit",
                    "mixture_fit",
                    "mg_response",
                    "polarization",
                )
            ],
        ]
    }
    write(OUT / "freeze.json", frozen)
    results = {str(s): evaluate(s, frozen[str(s)]) for s in SPECS}
    results["freeze"] = sha256(OUT / "freeze.json")
    write(OUT / "results.json", results)
    print([frozen[str(s)]["selected"] for s in SPECS])


if __name__ == "__main__":
    run()
