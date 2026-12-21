"""Rank unlabeled training-pool interventions. No reference calculation is launched."""

import sys
from io import StringIO

import numpy as np
from ase import Atoms
from ase.io import read as load_xyz
from ase.io import write as save
from transfer_data import paired

from compact_mlff.study.storage import read, sha256, write

from .auto_physics import ROOT, predict
from .curve_data import train
from .label256 import BASE, SEEDS, source
from .refine import field
from .research_candidate import reference
from .robust_checks import moved
from .selection_audit import fingerprint


def pool(name, seed):
    a, rows, _ = source(name, seed)
    times = np.array(
        [v["step"] for v in read(BASE / "plans" / f"{seed}.json")["items"]]
    )
    choices = []
    for low in (10000, 15000):
        row = max(
            (r for r in rows if low < r["step"] <= low + 5000),
            key=lambda r: abs(times - r["step"]).min(),
        )
        if abs(times - row["step"]).min() < 250:
            continue
        b = Atoms(numbers=a.numbers, positions=row["x"], pbc=True, cell=a.cell)
        b.wrap()
        b.info.update(
            role="unlabeled_training_candidate",
            system=name,
            group_id=seed,
            step=row["step"],
        )
        choices.append(b)
    return choices


def changes(a, name):
    if name == "mgcl2":
        for parity in range(2):
            b, meta = paired(
                a, 2 * (a.info["group_id"] * 100000 + a.info["step"]) + parity
            )
            i = meta["site"]
            if np.any(
                a.positions[a.get_distances(i, range(len(a)), mic=True) <= 4]
                != b.positions[a.get_distances(i, range(len(a)), mic=True) <= 4]
            ):
                raise ValueError("Inner environment changed")
            yield ("high_coord", "low_coord")[parity], [a.copy(), b], meta
    else:
        d = a.get_all_distances(mic=True)
        z = a.numbers
        for s, t, distances in (
            (17, 17, (2.55, 2.65)),
            (11, 17, (2.05,)),
            (11, 11, (1.92,)),
        ):
            i, j = np.unravel_index(
                np.where(
                    (d > 0) & (z[:, None] == s) & (z[None, :] == t), d, np.inf
                ).argmin(),
                d.shape,
            )
            for r in distances:
                b, _ = moved(a, i, j, r)
                new = b.get_all_distances(mic=True)
                mask = np.triu(np.ones_like(d, dtype=bool), 1)
                mask[min(i, j), max(i, j)] = False
                if new[mask].min() < max(1.6, 0.95 * d[mask].min()):
                    continue
                yield f"{s}-{t}-{r}", [b], {"i": int(i), "j": int(j), "distance": r}


def rank(name, model, frames, meta):
    delta = [predict(name, model, a)[1] - reference(name, a)[1] for a in frames]
    if len(frames) == 1:
        return float(np.linalg.norm(delta[0][[meta["i"], meta["j"]]], axis=1).max())
    i = meta["site"]
    meta["field_change"] = float(
        np.linalg.norm(field(frames[1])[i] - field(frames[0])[i])
    )
    return float(np.linalg.norm(delta[1][i] - delta[0][i]))


def run(name):
    root = ROOT / name
    path = root / "search/full.json"
    fit = read(path, read(root / "search/complete.json")["files"]["full.json"])["fit"]
    existing = {fingerprint(a) for a in train(name)}
    candidates = []
    for seed in SEEDS[name]:
        for a in pool(name, seed):
            for category, frames, meta in changes(a, name):
                if any(fingerprint(b) in existing for b in frames):
                    continue
                value = rank(name, fit, frames, meta)
                candidates.append((value, category, frames, meta))
    quota = (
        {"17-17-2.55": 2, "17-17-2.65": 2, "11-17-2.05": 2, "11-11-1.92": 2}
        if name == "nacl"
        else {"low_coord": 2, "high_coord": 2}
    )
    chosen = []
    used = set()
    for category, n in quota.items():
        for value, key, frames, meta in sorted(candidates, key=lambda item: -item[0]):
            seed = frames[0].info["group_id"]
            if category != key or seed in used:
                continue
            used.add(seed)
            for j, b in enumerate(frames):
                b.info.update(
                    config_id=f"ms8-{name}-{seed}-{b.info['step']}-{j}",
                    variant=key,
                    disagreement=value,
                    partner_index=j,
                    **meta,
                )
                chosen.append(b)
            n -= 1
            if n == 0:
                break
        if n:
            raise ValueError("Insufficient independent candidate parents")
    buf = StringIO()
    save(buf, chosen, format="extxyz", write_results=False)
    content = buf.getvalue()
    check = load_xyz(StringIO(content), ":", format="extxyz")
    signatures = {fingerprint(a) for a in check}
    if (
        len(check) != 8
        or len(signatures) != 8
        or signatures & existing
        or any(a.calc is not None for a in check)
    ):
        raise ValueError("Invalid candidate export")
    out = root / "candidates.extxyz"
    if out.exists() and out.read_text() != content:
        raise ValueError("Different previous selection")
    out.write_text(content)
    write(
        root / "candidates.json",
        {
            "source": sha256(__file__),
            "model": sha256(path),
            "total_units": len(candidates),
            "frames": [a.info for a in chosen],
            "export": sha256(out),
        },
    )
    print(name, len(candidates), len(chosen))


if __name__ == "__main__":
    run(sys.argv[1])
