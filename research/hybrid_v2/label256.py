"""Immutable training-only plans, resumable single-GPU QE and atomic exports."""

import sys
import time
from itertools import zip_longest

import liquid
import numpy as np
import selection
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as load
from ase.io import write as save
from audit_qe import audit
from campaign import claim
from reference import BASE as NA_SPEC
from reference import point, recipe
from salt_common import BRANCHES, lease, read, sha256, write
from salt_common import OUT as NA
from stages_qe import bounds, settings
from transfer_data import check_reference, paired

from .generate import embed, pick
from .pilot import contacts, frames
from .salts_v2 import HERE, batch
from .sample256 import BASE, SEEDS


def initial(name):
    if name == "nacl":
        train = frames("train")
        for a in train:
            a.info["variant"] = "challenge" if a.info["challenge"] else "original"
        for a, *_ in contacts(train, "train"):
            a.info["variant"] = "compressed"
            a.info["parent"] = a.info["config_id"].rsplit("-", 1)[0]
            train.append(a)
    elif name == "mgcl2":
        train = batch(4, "train")
    else:
        raise ValueError(name)
    if len(train) != {"nacl": 46, "mgcl2": 16}[name]:
        raise ValueError("Seed set changed")
    return train


def source(name, seed):
    if seed not in SEEDS[name]:
        raise ValueError("Unknown seed")
    ready = read(BASE / "ready" / f"{seed}.json")
    if (
        ready["sampler"] != sha256(HERE / "sample256.py")
        or ready["name"] != name
        or ready["seed"] != seed
    ):
        raise ValueError("Sampler changed")
    if name == "nacl":
        BRANCHES[seed] = BRANCHES[7401 + (seed - 7601) % 3]
        selection.OUT = BASE / "nacl"
        folder = BASE / "nacl/md" / str(seed)
        read(folder / "complete.json", ready["source"])
        rows = list(selection.pool(seed).values())
        a = selection.frame(rows[0])
    else:
        liquid.TRIAL = BASE / "md"
        screen = read(BASE / "md" / name / str(seed) / "screen.json", ready["source"])
        mat, a, rows, files = liquid.trajectory(name, seed)
        if mat.split != "pool" or not screen["passed"] or screen["source"] != files:
            raise ValueError("Missing liquid gate")
        rows = rows[200:]
    return a, rows, ready


def choose(a, rows, count):
    # Retain multiple choices per time stratum while guaranteeing 500 fs spacing.
    t = np.array([r["step"] for r in rows])
    centers = 10000 + (np.arange(count) + 0.5) * 10000 / count
    keep = np.where(abs(t[:, None] - centers).min(1) <= 100)[0]
    b, _ = embed(a, np.array([rows[i]["x"] for i in keep]))
    start = [int(np.abs(t[keep] - v).argmin()) for v in (12500, 17500)]
    ids = keep[pick(t[keep], start, b, count - 2)]
    if np.diff(np.sort(t[ids])).min() < 500:
        raise ValueError("Correlated times")
    return ids


def plan(name, seed):
    path = BASE / "plans" / f"{seed}.json"
    if not path.exists():
        a, rows, ready = source(name, seed)
        items = []
        for k, idx in enumerate(choose(a, rows, 14 if name == "nacl" else 10)):
            row = rows[idx]
            a.positions[:] = row["x"]
            a.wrap()
            variants = [("original", a)]
            meta = {}
            if name == "mgcl2":
                b, meta = paired(a, seed * 100 + k)
                variants.append(("outer", b))
            for variant, obj in variants:
                key = f"{name}-{seed}-{row['step']}-{variant}"
                items.append(
                    {
                        "id": key,
                        "step": row["step"],
                        "variant": variant,
                        "positions": obj.positions.tolist(),
                        "meta": meta,
                    }
                )
        write(
            path,
            {
                "origin": ready,
                "source": sha256(__file__),
                "generator": sha256(HERE / "generate.py"),
                "numbers": a.numbers.tolist(),
                "cell": a.cell.array.tolist(),
                "items": items,
            },
        )
    p = read(path)
    if (
        p["origin"] != read(BASE / "ready" / f"{seed}.json")
        or p["origin"]["name"] != name
        or p["source"] != sha256(__file__)
        or p["generator"] != sha256(HERE / "generate.py")
    ):
        raise ValueError("Changed plan")
    return p


def structure(p, item):
    a = Atoms(
        numbers=p["numbers"], positions=item["positions"], cell=p["cell"], pbc=True
    )
    a.info.update(
        system=p["origin"]["name"],
        role="train",
        group_id=p["origin"]["seed"],
        config_id=item["id"],
        variant=item["variant"],
        **item["meta"],
    )
    return a


def config(name):
    if name == "nacl":
        decision = read(NA / "pilot/decision.json")
        if not decision["passed"] or decision["recipe"] != list(NA_SPEC):
            raise ValueError("NaCl reference")
        return NA_SPEC, recipe(NA_SPEC)
    if name != "mgcl2":
        raise ValueError(name)
    check_reference(name)
    spec = bounds(name)
    return spec, settings(initial(name)[0], spec)


def label(gpu, p, item, spec, cfg, end):
    folder = BASE / "qe" / item["id"]
    a = structure(p, item)
    if not (folder / "result.json").exists():
        with lease(gpu):
            if time.time() + 3600 > end:
                raise TimeoutError("Expansion window ended")
            point(a, folder, spec, profile=cfg, timeout=3600)
    result = point(a, folder, spec, profile=cfg, cached_only=True)
    write(folder / "audit.json", audit(folder))
    write(
        BASE / "done" / f"{item['id']}.json",
        {
            "result": sha256(folder / "result.json"),
            "audit": sha256(folder / "audit.json"),
            "identity": sha256(folder / "identity.json"),
            "seconds": result["elapsed"],
        },
    )


def export(name):
    old = initial(name)
    sets = []
    receipts = {}
    for seed in SEEDS[name]:
        p = plan(name, seed)
        group = []
        for item in p["items"]:
            key = item["id"]
            folder = BASE / "qe" / key
            rec = read(BASE / "done" / f"{key}.json")
            r = read(folder / "result.json", rec["result"])
            identity = read(folder / "identity.json", rec["identity"])
            read(folder / "audit.json", rec["audit"])
            if (
                identity["positions"] != item["positions"]
                or identity["cell"] != p["cell"]
                or identity["numbers"] != p["numbers"]
            ):
                raise ValueError("Geometry changed")
            a = structure(p, item)
            a.calc = SinglePointCalculator(
                a, energy=r["energy"], forces=np.asarray(r["forces"])
            )
            group.append(a)
            receipts[key] = rec
        sets.append(group)
    unit = 2 if name == "mgcl2" else 1
    ordered = old + [
        a
        for i in range(0, len(sets[0]), unit)
        for group in sets
        for a in group[i : i + unit]
    ]
    if len(ordered) != 256 or len({a.info["config_id"] for a in ordered}) != 256:
        raise ValueError("Wrong size")
    seen = set()
    for a in ordered:
        sig = (
            a.cell.array.round(6).tobytes(),
            a.get_scaled_positions().round(6).tobytes(),
        )
        if (
            sig in seen
            or a.info["role"] != "train"
            or not np.isfinite(a.get_forces()).all()
            or not np.isfinite(a.get_potential_energy())
        ):
            raise ValueError("Invalid or repeated label")
        seen.add(sig)
        info = a.info
        a.info = {
            k: info[k]
            for k in ("config_id", "variant", "site", "parent", "coordination", "max_A")
            if k in info
        }
        a.info.update(role="train", system=name, group_id=int(info["group_id"]))
        for k in set(a.arrays) - {"positions", "numbers"}:
            del a.arrays[k]
    root = BASE / "datasets" / name
    root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for n in (32, 64, 128, 256):
        path = root / f"train-{n}.extxyz"
        tmp = path.with_suffix(".tmp")
        save(tmp, ordered[:n], format="extxyz")
        check = load(tmp, ":", format="extxyz")
        for a, b in zip(ordered[:n], check, strict=True):
            if a.info["config_id"] != b.info["config_id"]:
                raise ValueError("ID changed")
            np.testing.assert_allclose(
                a.get_forces(), b.get_forces(), atol=1e-8, rtol=0
            )
            np.testing.assert_allclose(
                a.get_potential_energy(), b.get_potential_energy(), atol=1e-8, rtol=0
            )
        if path.exists() and sha256(path) != sha256(tmp):
            raise ValueError("Export changed")
        tmp.replace(path)
        hashes[path.name] = sha256(path)
    write(
        root / "manifest.json",
        {
            "files": hashes,
            "reused": [a.info["config_id"] for a in old],
            "new": receipts,
            "plans": {
                str(s): sha256(BASE / "plans" / f"{s}.json") for s in SEEDS[name]
            },
            "source": sha256(__file__),
        },
    )


def run(gpu):
    end = read(BASE / "window.json")["end"]
    configs = {name: config(name) for name in SEEDS}
    for pair in zip_longest(*SEEDS.values()):
        for name, seed in zip(SEEDS, pair, strict=True):
            if seed is None:
                continue
            while not (BASE / "ready" / f"{seed}.json").exists():
                if time.time() > end:
                    raise TimeoutError("No screened trajectory")
                time.sleep(60)
            p = plan(name, seed)
            unit = 2 if name == "mgcl2" else 1
            for i, item in enumerate(p["items"]):
                if i // unit % 2 == gpu:
                    label(gpu, p, item, *configs[name], end)
            if seed == SEEDS[name][-1]:
                write(BASE / f"{name}-{gpu}-done.json", {"source": sha256(__file__)})
                if (BASE / f"{name}-{1 - gpu}-done.json").exists():
                    with claim(BASE / f"{name}.lock") as locked:
                        if locked:
                            export(name)
                            print(name, "256 exported", flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
