"""Freeze matched additions and independent prospective evaluation geometries."""

import sys

import liquid
import numpy as np
import selection
from ase import Atoms
from ase.io import read as load_xyz
from transfer_data import paired

from compact_mlff.study.storage import read, sha256, write

from .. import label256
from ..auto_export import PACKAGE
from ..curve_data import DATA, train
from ..robust_checks import moved
from ..selection_audit import fingerprint
from . import sample
from .sample import BASE, SEEDS, TIMES


def record(a, key, arm, seed, step, kind, site=None):
    return {
        "id": key,
        "arm": arm,
        "seed": int(seed),
        "step": int(step),
        "kind": kind,
        "site": None if site is None else int(site),
        "numbers": a.numbers.tolist(),
        "cell": a.cell.array.tolist(),
        "positions": a.positions.tolist(),
    }


def atoms(row):
    a = Atoms(
        numbers=row["numbers"], positions=row["positions"], cell=row["cell"], pbc=True
    )
    a.info.update(
        config_id=row["id"],
        group_id=row["seed"],
        variant=row["kind"],
        role="evaluation" if row["arm"] == "evaluation" else "train",
    )
    if row["site"] is not None:
        a.info["site"] = row["site"]
    return a


def additions(name):
    path = PACKAGE / f"{name}-candidates.extxyz"
    if sha256(path) != read(PACKAGE / "static-files.json")[path.name]:
        raise ValueError("Changed candidate pool")
    targeted = load_xyz(path, ":")
    rows = []
    size = 2 if name == "mgcl2" else 1
    if len(targeted) != 8:
        raise ValueError("Unexpected batch")
    for i in range(0, 8, size):
        parent = targeted[i].info
        seed = int(parent["group_id"])
        step = int(parent["step"])
        a, snapshots, _ = label256.source(name, seed)
        times = {r["step"]: r for r in snapshots}
        previous = [
            v["step"] for v in read(label256.BASE / "plans" / f"{seed}.json")["items"]
        ]
        if step not in times or min(abs(step - t) for t in previous) < 250:
            raise ValueError("Invalid parent")
        for j, b in enumerate(targeted[i : i + size]):
            if (
                b.calc
                or int(b.info["group_id"]) != seed
                or int(b.info["step"]) != step
                or b.info["partner_index"] != j
            ):
                raise ValueError("Broken candidate provenance")
            rows.append(
                record(
                    b,
                    b.info["config_id"],
                    "targeted",
                    seed,
                    step,
                    b.info["variant"],
                    b.info.get("site"),
                )
            )
        if size == 1:
            chosen = [step]
        else:
            # Two unmodified MD frames from the same melt, one per time block.
            chosen = []
            for low in (10000, 15000):
                eligible = [
                    t
                    for t in times
                    if low < t <= low + 5000
                    and abs(t - step) >= 500
                    and all(abs(t - u) >= 500 for u in chosen)
                ]
                t = max(eligible, key=lambda t: min(abs(t - u) for u in previous))
                if min(abs(t - u) for u in previous) < 250:
                    raise ValueError("No time-separated control")
                chosen.append(t)
        for t in chosen:
            a.positions[:] = times[t]["x"]
            a.wrap()
            rows.append(
                record(
                    a,
                    f"ms8-{name}-{seed}-{t}-ordinary",
                    "ordinary",
                    seed,
                    t,
                    "original",
                )
            )
    return rows


def challenge(a, seed, index):
    if 12 in a.numbers:
        b, meta = paired(a, seed * 10 + index)
        return b, meta["site"], "outer"
    # Round-robin species pairs across time and state points.
    s, t, r = ((17, 17, 2.6), (11, 17, 2.075), (11, 11, 2.0))[(seed - 7801 + index) % 3]
    d = a.get_all_distances(mic=True)
    z = a.numbers
    i, j = np.unravel_index(
        np.where((z[:, None] == s) & (z[None, :] == t) & (d > 0), d, np.inf).argmin(),
        d.shape,
    )
    b, _ = moved(a, i, j, r)
    return b, None, f"{s}-{t}-{r}"


def evaluation(name):
    sample.setup()
    ready = read(BASE / f"{name}-sampled.json")
    rows = []
    for seed in SEEDS[name]:
        receipt = read(BASE / "screen" / f"{seed}.json", ready[str(seed)])
        if receipt["source"] != sha256(sample.__file__) or receipt["seed"] != seed:
            raise ValueError("Invalid sample receipt")
        if name == "nacl":
            folder = selection.OUT / "md" / str(seed)
            files = read(folder / "complete.json", receipt["record"])
            seq = [
                r
                for k, h in files.items()
                if k.startswith("chunk-")
                for r in read(folder / k, h)
            ]
        else:
            report = read(
                liquid.TRIAL / name / str(seed) / "screen.json", receipt["record"]
            )
            _, a, seq, files = liquid.trajectory(name, seed)
            if not report["passed"] or files != report["source"]:
                raise ValueError("Liquid check failed")
        for index, t in enumerate(TIMES):
            (row,) = [r for r in seq if r["step"] == t]
            if name == "nacl":
                a = selection.frame(row)
            else:
                a.positions[:] = row["x"]
                a.wrap()
            b, site, kind = challenge(a, seed, index)
            for j, (obj, variant) in enumerate(((a, "original"), (b, kind))):
                rows.append(
                    record(
                        obj,
                        f"probe-{name}-{seed}-{t}-{j}",
                        "evaluation",
                        seed,
                        t,
                        variant,
                        site,
                    )
                )
    return rows


def freeze(name, stage):
    data = train(name)
    known = {fingerprint(a) for a in data}
    prior = {int(a.info["group_id"]) for a in data}
    if prior.intersection(SEEDS[name]):
        raise ValueError("Overlapping melt seeds")
    if stage == "training":
        rows = additions(name)
        for arm in ("targeted", "ordinary"):
            if sum(r["arm"] == arm for r in rows) != 8:
                raise ValueError("Unbalanced arms")
    else:
        extra = read(BASE / f"{name}-training.json")["rows"]
        known.update(fingerprint(atoms(r)) for r in extra)
        rows = evaluation(name)
        if len(rows) != 12:
            raise ValueError("Incomplete evaluation")
    for r in rows:
        a = atoms(r)
        sig = fingerprint(a)
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        if (
            sig in known
            or d.min() < 1.35
            or not np.isfinite(d[np.triu_indices(len(a), 1)]).all()
            or (r["seed"] in prior) != (stage == "training")
        ):
            raise ValueError(f"Invalid geometry {r['id']}")
        known.add(sig)
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate ID")
    write(
        BASE / f"{name}-{stage}.json",
        {
            "code": sha256(__file__),
            "training": sha256(DATA / name / "manifest.json"),
            "rows": rows,
        },
    )
    print("Verified", stage, name, len(rows), flush=True)


if __name__ == "__main__":
    for salt in SEEDS:
        freeze(salt, sys.argv[1])
