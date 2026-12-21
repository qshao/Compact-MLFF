"""Split-safe composition transfer dataset and MgCl2 paired environments."""

import sys

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as load
from ase.io import write as save
from scipy.spatial.distance import cdist

from liquid import TRIAL, distances, screen, trajectory
from pilot import accurate, difference
from salt_common import read, sha256, write
from stages_qe import INDEX, STUDY, bounds, label, snapshot

MIX = ("licl-000", "licl-025", "licl-075", "licl-100")
ENDPOINTS = (MIX[0], MIX[-1])


def descriptor(x, L, z):
    d = distances(x, L)
    np.fill_diagonal(d, np.inf)
    v = x[:, None] - x[None, :]
    v -= L * np.rint(v / L)
    v /= d[:, :, None]
    feat = []
    for species in np.unique(z):
        for neighbor in np.unique(z):
            mask = np.ix_(z == species, z == neighbor)
            for center in (2.0, 2.6, 3.2, 4.0, 4.7):
                w = np.exp(-(((d[mask] - center) / 0.45) ** 2))
                m = np.einsum("ij,ijc->ic", w, v[mask])
                t = np.einsum("ij,ijc,ijd->icd", w, v[mask], v[mask])
                for y in (
                    w.sum(1),
                    np.linalg.norm(m, axis=1),
                    np.linalg.norm(t, axis=(1, 2)),
                ):
                    feat.extend([y.mean(), *np.quantile(y, [0.05, 0.95])])
    return feat


def choose(name, seed):
    _, a, rows, source = trajectory(name, seed)
    check = read(TRIAL / name / str(seed) / "screen.json")
    if check["source"] != source or not check["passed"]:
        raise ValueError("Liquid check failed")
    rows = rows[200:]
    x = np.array([descriptor(np.asarray(r["x"]), r["length"], a.numbers) for r in rows])
    x = (x - x.mean(0)) / x.std(0).clip(0.02)
    t = np.array([r["step"] for r in rows])
    picked = [12500, 17500]
    for k in range(6):
        y = t < 15000 if k % 2 == 0 else t >= 15000
        allowed = y & (np.abs(t[:, None] - picked).min(1) >= 500)
        d = cdist(x, x[np.isin(t, picked)]).min(1)
        if not allowed.any():
            raise ValueError("No separated time")
        picked.append(int(t[np.where(allowed, d, -1).argmax()]))
    return picked


def paired(a, seed):
    # Move only the outer environment and reject novel close contacts.
    x = a.positions
    L = a.cell[0, 0]
    d = distances(x, L)
    cl = a.numbers == 17
    mg = np.flatnonzero(~cl)
    counts = (d[mg][:, cl] < 3.15).sum(1)
    i = int(mg[np.argmin(counts) if seed % 2 else np.argmax(counts)])
    rng = np.random.default_rng(seed)
    b = a.copy()
    outer = d[i] > 4
    u = rng.normal(size=(outer.sum(), 3))
    u -= u.mean(0)
    u *= 0.15 / np.linalg.norm(u, axis=1).max()
    for _ in range(6):
        b.positions[outer] = x[outer] + u
        new = distances(b.positions, L)
        acceptable = True
        for p, q in ((cl, cl), (cl, ~cl), (~cl, ~cl)):
            active = p[:, None] & q[None, :] & (d > 0)
            if new[active].min() < 0.97 * d[active].min():
                acceptable = False
        if acceptable:
            if not np.array_equal(d[i] < 3.5, new[i] < 3.5):
                raise ValueError("First shell")
            return b, {
                "site": i,
                "coordination": int((d[i, cl] < 3.15).sum()),
                "max_A": float(np.linalg.norm(u, axis=1).max()),
            }
        u *= 0.7
    raise ValueError("No safe pair")


def check_reference(name):
    if name not in (*MIX, "mgcl2"):
        raise ValueError("Invalid development composition")
    for n in ENDPOINTS if name in MIX else (name,):
        folder = STUDY / n / "convergence"
        ref = read(folder / "decision.json")
        if (
            not ref["passed"]
            or ref["spec"] != list(bounds(name))
            or ref["trajectory"]
            != sha256(TRIAL / n / str(9400 + INDEX[n]) / "screen.json")
        ):
            raise ValueError("No matching converged recipe")
        for t in (12500, 17500):
            src = folder / str(t)
            lo = read(src / "base/result.json")
            if not accurate(difference(lo, read(src / "tight/result.json"))):
                raise ValueError("Cutoff failure")
        if not accurate(difference(lo, read(src / "mesh/result.json"))):
            raise ValueError("Mesh failure")


def collect(name, gpu, role):
    check_reference(name)
    if role not in ("train", "validation"):
        raise ValueError(role)
    seed = (9400 if role == "train" else 9500) + INDEX[name]
    check = screen(name, seed)
    if not check["passed"]:
        raise ValueError("Invalid trajectory")
    steps = choose(name, seed) if role == "train" else [11500, 18500]
    root = STUDY / name / role
    write(
        root / "selection.json",
        {
            "seed": seed,
            "steps": steps,
            "screen": sha256(TRIAL / name / str(seed) / "screen.json"),
        },
    )
    frames = []
    records = {}
    for k, t in enumerate(steps):
        a = snapshot(name, seed, t)
        variants = [("original", a, {})]
        if name == "mgcl2":
            b, meta = paired(a, seed * 100 + k)
            variants = [("original", a, meta), ("outer", b, meta)]
        for typ, b, meta in variants:
            key = f"{name}-{seed}-{t}-{typ}"
            folder = root / key
            if (
                role == "train"
                and name in (*ENDPOINTS, "mgcl2")
                and typ == "original"
                and t in (12500, 17500)
            ):
                folder = STUDY / name / "convergence" / str(t) / "base"
            r = label(b, folder, bounds(name), gpu)
            b.info.update(
                config_id=key, group_id=str(seed), role=role, variant=typ, **meta
            )
            b.calc = SinglePointCalculator(
                b, energy=r["energy"], forces=np.array(r["forces"])
            )
            frames.append(b)
            records[key] = {
                "source": str(folder.relative_to(STUDY)),
                "receipt": sha256(folder / "result.json"),
            }
    tmp = root / "pending.extxyz"
    save(tmp, frames)
    for a, b in zip(frames, load(tmp, ":"), strict=True):
        if a.info["config_id"] != b.info["config_id"]:
            raise ValueError("ID mismatch")
        np.testing.assert_allclose(a.get_forces(), b.get_forces(), atol=1e-8)
    path = root / "data.extxyz"
    if path.exists() and sha256(path) != sha256(tmp):
        raise ValueError("Changed export")
    tmp.replace(path)
    write(root / "dataset.json", {"records": records, "file": sha256(path)})


if __name__ == "__main__":
    for n in sys.argv[3:]:
        collect(n, int(sys.argv[1]), sys.argv[2])
