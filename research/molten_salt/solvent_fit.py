"""Molecular pilot selection, DFT export and fixed-budget regression."""

import sys
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as load
from ase.io import write as save
from scipy.linalg import solve

from dataset import errors
from liquid import material_paths, trajectory
from molecule_model import TOTAL, WIDTH, Molecular
from salt_common import read, sha256, write
from solvent import source
from stages_qe import INDEX, STUDY, bounds, label, snapshot

LIQUIDS = ("emim-bf4", "emim-tfsi", "bmim-bf4")
NAMES = ("reline", *LIQUIDS)


def choose(name, seed, role):
    if name not in NAMES or role not in ("train", "validation"):
        raise ValueError("Not development")
    _, _, rows, files = trajectory(name, seed)
    screen = read(material_paths(name, seed)[1] / "screen.json")
    if not screen["passed"] or screen["source"] != files:
        raise ValueError("Rejected trajectory")
    if role == "validation":
        return [23000, 37000]
    rows = rows[400:]
    t = np.array([r["step"] for r in rows])

    def features(r):
        m = r["motifs"]
        angle = np.deg2rad(m["torsions"])
        x = np.asarray(r["x"])
        u = []
        if name == "reline":
            # Urea C->O alignment with the nearest chloride in each fragment.
            vec = x[90::8] - x[89::8]
            v = x[None, 84:88] - x[89::8, None, :]
            for d in (vec, v):
                d -= r["length"] * np.rint(d / r["length"])
            k = np.linalg.norm(v, axis=2).argmin(1)
            v = v[np.arange(len(k)), k]
            y = (v * vec).sum(1) / (
                np.linalg.norm(v, axis=1) * np.linalg.norm(vec, axis=1)
            )
            u = [y.mean(), y.min(), y.max()]
        return [
            len(m["hb"]),
            m["min_ion"],
            *m["bond_range"],
            np.sin(angle).mean(),
            np.cos(angle).mean(),
            np.cos(2 * angle).mean(),
            *u,
        ]

    X = np.array([features(r) for r in rows])
    X = (X - X.mean(0)) / X.std(0).clip(0.01)
    picks = [25000, 35000]
    for k in range(4):
        d = np.linalg.norm(X[:, None, :] - X[np.isin(t, picks)], axis=2).min(1)
        mask = (np.abs(t[:, None] - picks).min(1) >= 1000) & (
            (t < 30000) if k % 2 == 0 else (t >= 30000)
        )
        if not mask.any():
            raise ValueError("Empty interval")
        picks.append(int(t[np.argmax(np.where(mask, d, -1))]))
    return picks


def collect(name, role, gpu):
    if name not in NAMES:
        raise ValueError("Reserved system")
    seed = (9400 if role == "train" else 9500) + INDEX[name]
    steps = choose(name, seed, role)
    root = STUDY / name
    gate = read(root / "convergence/decision.json")
    if (
        not gate["passed"]
        or gate["spec"] != list(bounds(name))
        or gate["trajectory"]
        != sha256(material_paths(name, 9400 + INDEX[name])[1] / "screen.json")
    ):
        raise ValueError("Invalid convergence")
    dest = root / role
    write(
        dest / "selection.json",
        {
            "steps": steps,
            "seed": seed,
            "source": sha256(material_paths(name, seed)[1] / "screen.json"),
        },
    )
    records = {}
    batch = []
    for t in steps:
        a = snapshot(name, seed, t)
        key = f"{name}-{seed}-{t}"
        path = (
            root / "convergence" / str(t) / "base"
            if role == "train" and t in (25000, 35000)
            else dest / key
        )
        rec = label(a, path, bounds(name), gpu)
        records[key] = sha256(path / "result.json")
        a.info.update(config_id=key, role=role, group_id=str(seed))
        a.calc = SinglePointCalculator(
            a, energy=rec["energy"], forces=np.array(rec["forces"])
        )
        batch.append(a)
    tmp = dest / "pending.extxyz"
    save(tmp, batch)
    for a, b in zip(batch, load(tmp, ":"), strict=True):
        np.testing.assert_allclose(a.get_forces(), b.get_forces(), atol=1e-8)
        np.testing.assert_array_equal(a.arrays["fragment"], b.arrays["fragment"])
    path = dest / "data.extxyz"
    if path.exists() and sha256(tmp) != sha256(path):
        raise ValueError("Changed dataset")
    tmp.replace(path)
    write(dest / "dataset.json", {"records": records, "file": sha256(path)})


def design(name, role):
    if name not in NAMES or role not in ("train", "validation"):
        raise ValueError("Invalid split")
    seed = (9400 if role == "train" else 9500) + INDEX[name]
    _, a, h, top = source(name, seed)
    model = Molecular(a, h)
    dest = STUDY / name / role
    f = dest / "data.extxyz"
    manifest = read(dest / "dataset.json")
    if sha256(f) != manifest["file"]:
        raise ValueError("Changed inputs")
    batch = load(f, ":")
    if len(batch) != (6 if role == "train" else 2):
        raise ValueError("Frame count")
    matrices = []
    for a in batch:
        key = a.info["config_id"]
        if (
            key not in manifest["records"]
            or a.info["role"] != role
            or int(a.info["group_id"]) != seed
            or a.info["system"] != name
        ):
            raise ValueError("Leakage")
        top.check(a.positions)
        p = dest / (key + ".npz")
        tag = sha256(Path(__file__).with_name("molecule_model.py")) + sha256(f)
        if not p.exists():
            np.savez(p.with_suffix(".tmp.npz"), matrix=model.design(a), tag=tag)
            p.with_suffix(".tmp.npz").replace(p)
        with np.load(p) as v:
            if str(v["tag"]) != tag:
                raise ValueError("Incompatible cache")
            matrices.append(v["matrix"])
    X = np.stack(matrices)
    Y = (
        np.array(
            [np.r_[a.get_potential_energy(), a.get_forces().ravel()] for a in batch]
        )
        - X[:, :, -1]
    )
    return X[:, :, :-1], Y, batch, top


def fit(groups, width, penalty=0.01):
    A = []
    B = []
    means = {}
    for name, (X, y, frames, _) in groups.items():
        n = len(frames[0])
        D = X[:, :, :width].copy()
        b = y.copy()
        avg = D[:, 0].mean(0)
        offset = b[:, 0].mean()
        means[name] = (avg, offset, n)
        D[:, 0] = (D[:, 0] - avg) * 4 * np.sqrt(3 / n)
        b[:, 0] = (b[:, 0] - offset) * 4 * np.sqrt(3 / n)
        A.append(D.reshape(-1, width))
        B.append(b.ravel())
    D = np.vstack(A)
    scale = np.linalg.norm(D, axis=0).clip(0.01)
    D /= scale
    w = (
        solve(
            D.T @ D + penalty * np.eye(width), D.T @ np.concatenate(B), assume_a="pos"
        )
        / scale
    )
    offsets = {name: float((e - v @ w) / n) for name, (v, e, n) in means.items()}
    return {"weights": w.tolist(), "offsets_eV_atom": offsets, "penalty": penalty}


def score(name, valid, fit):
    X, y, frames, top = valid
    n = len(frames[0])
    w = np.asarray(fit["weights"])
    d = X[:, :, : len(w)] @ w - y
    d[:, 0] += n * fit["offsets_eV_atom"][name]
    f = d[:, 1:].reshape(-1, n, 3)
    z = np.array(frames[0].get_chemical_symbols())
    motif = []
    ion = []
    for a in frames:
        mask = np.zeros(n, bool)
        for ids in top.motifs(a.positions)["hb"]:
            mask[ids] = True
        motif.append(mask)
        dist = top.check(a.positions)
        charges = top.q[top.f]
        ion.append(((charges[:, None] * charges[None, :] < 0) & (dist < 3.5)).any(1))
    return {
        "energy_meV_atom": float(1000 * np.sqrt(np.mean(d[:, 0] ** 2)) / n),
        "all": errors(f),
        "species": {s: errors(f[:, z == s]) for s in sorted(set(z))},
        "motifs": {
            k: errors(f[np.asarray(v)])
            for k, v in [("Hbond", motif), ("counterion", ion)]
            if np.any(v)
        },
    }


def run(stage):
    names = {5: ("reline",), 6: LIQUIDS}[stage]
    train = {n: design(n, "train") for n in names}
    root = STUDY / f"ms{stage}"
    fits = {n: fit({n: train[n]}, TOTAL) for n in names}
    fits["local" if stage == 5 else "joint"] = fit(
        train, WIDTH if stage == 5 else TOTAL
    )
    write(
        root / "freeze.json",
        {
            "models": fits,
            "datasets": {n: sha256(STUDY / n / "train/dataset.json") for n in names},
            "code": sha256(Path(__file__).with_name("molecule_model.py")),
        },
    )
    valid = {n: design(n, "validation") for n in names}
    report = {
        n: {
            k: score(n, valid[n], v)
            for k, v in fits.items()
            if n in v["offsets_eV_atom"]
        }
        for n in names
    }
    write(root / "validation.json", report)
    print(report)


if __name__ == "__main__":
    if sys.argv[2] == "fit":
        run(int(sys.argv[3]))
    else:
        for name in sys.argv[2:]:
            for role in ("train", "validation"):
                collect(name, role, int(sys.argv[1]))
