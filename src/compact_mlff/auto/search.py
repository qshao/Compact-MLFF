"""Dataset fingerprints, trial priorities, persistent history and Pareto selection."""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from ..physics.base import content_hash


def characterize(pool):
    x = np.vstack([f.x for f in pool])
    eigen = np.linalg.eigvalsh(np.cov(x.T))
    norms = np.concatenate([np.linalg.norm(f.atoms.get_forces(), axis=1) for f in pool])
    return dict(
        atoms=len(pool[0].atoms),
        elements=sorted(set(pool[0].atoms.get_chemical_symbols())),
        frames=len(pool),
        groups=len({f.parent for f in pool}),
        periodic=bool(pool[0].atoms.pbc.all()),
        effective_rank=float(eigen.sum() ** 2 / max(1e-20, eigen @ eigen)),
        force_percentiles_eV_A=np.percentile(norms, [10, 50, 95, 100]).tolist(),
        energy_sd_meV_atom=float(
            1000 * np.std([f.atoms.get_potential_energy() / len(f.atoms) for f in pool])
        ),
    )


def catalog(cutoff, proposals):
    grid = {}
    for family in ("radial", "angular", "message"):
        for width, depth in ((8, 1), (16, 2), (32, 2)):
            key = f"{family}-{width}"
            grid[key] = dict(
                family=family,
                width=width,
                depth=depth,
                cutoff=cutoff if width > 8 else min(cutoff, 4.0),
                radial=6 if width == 8 else 10,
                lr=0.004 if depth == 1 else 0.002,
                repulsion=True,
            )
    for name, extra in proposals.items():
        if (
            not isinstance(name, str)
            or not isinstance(extra, dict)
            or not all(isinstance(k, str) for k in extra)
        ):
            raise ValueError("Invalid neural candidate")
        spec = dict(grid["angular-16"], **extra)
        if (
            name in ("student", "distilled", "compressed", "pruned")
            or name in grid
            or not name.isidentifier()
            or set(spec) != set(grid["angular-16"])
            or spec["family"] not in ("radial", "angular", "message")
            or any(
                type(spec[k]) != int or not 1 <= spec[k] <= 256
                for k in ("width", "depth", "radial")
            )
            or spec["depth"] > 5
            or spec["radial"] < 2
            or any(type(spec[k]) not in (int, float) for k in ("lr", "cutoff"))
            or not 0 < spec["lr"] < 1
            or not 0 < spec["cutoff"] <= cutoff
            or type(spec["repulsion"]) != bool
        ):
            raise ValueError("Invalid neural candidate")
        grid[name] = spec
    return grid


@contextmanager
def connection(path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS trials (run TEXT, trial TEXT, device TEXT, dataset TEXT, parameters TEXT, performance TEXT, PRIMARY KEY(run,trial))"
        )
        yield db


def vector(row):
    return np.log1p(
        [
            row["atoms"],
            row["frames"],
            row["effective_rank"],
            row["energy_sd_meV_atom"],
            *row["force_percentiles_eV_A"],
        ]
    )


def recommend(database, signature, hardware, grid, count):
    # Inverse-distance weighted retrieval. History may prioritize, never qualify.
    evidence = {}
    if database:
        with connection(database) as db:
            for key, data, parameters, perf in db.execute(
                "SELECT trial,dataset,parameters,performance FROM trials WHERE device=? ORDER BY run,trial",
                (hardware,),
            ):
                previous = json.loads(data)
                if (
                    previous["periodic"] != signature["periodic"]
                    or previous["elements"] != signature["elements"]
                    or any(
                        previous.get(k) != signature.get(k)
                        for k in ("method", "timing")
                    )
                    or key not in grid
                    or json.loads(parameters) != grid[key]
                ):
                    continue
                metric = json.loads(perf)
                distance = np.linalg.norm(vector(previous) - vector(signature))
                evidence.setdefault(key, []).append(
                    (float(distance), metric["ratio"], metric["p95_ms"])
                )
    scores = {}
    for key, rows in evidence.items():
        neighbors = np.array(sorted(rows)[:5])
        w = 1 / (0.1 + neighbors[:, 0])
        scores[key] = dict(
            samples=len(rows),
            estimate=float(
                np.average(neighbors[:, 1] + 0.01 * neighbors[:, 2], weights=w)
            ),
        )
    preferred = (
        ["angular-16", "radial-8", "message-16", "radial-16", "angular-8", "message-8"]
        if signature["effective_rank"] > 2
        else [
            "radial-8",
            "angular-16",
            "message-16",
            "angular-8",
            "radial-16",
            "message-8",
        ]
    )
    order = list(
        dict.fromkeys(
            preferred[:3]
            + (["short-radial"] if "short-radial" in grid else [])
            + sorted(scores, key=lambda k: scores[k]["estimate"])
            + list(grid)[9:]
            + preferred
            + list(grid)
        )
    )
    return dict(selected=order[:count], prior=scores)


def save_history(path, protocol, results):
    sig = protocol["signature"]
    with connection(path) as db:
        for row in results:
            db.execute(
                "INSERT OR IGNORE INTO trials VALUES(?,?,?,?,?,?)",
                (
                    content_hash(protocol),
                    row["name"],
                    protocol["hardware"],
                    json.dumps(sig),
                    json.dumps(row["spec"]),
                    json.dumps(row),
                ),
            )


def promote(rows, eta):
    ranked = sorted(rows, key=lambda r: (r["ratio"], r["p95_ms"], r["name"]))
    n = min(len(rows), max(2, int(np.ceil(len(rows) / eta))))
    keep = ranked[:n]
    # Reserve one slot for the best distinct family.
    if len({r["spec"]["family"] for r in keep}) == 1:
        alt = next(
            (r for r in ranked[n:] if r["spec"]["family"] != keep[0]["spec"]["family"]),
            None,
        )
        if alt:
            keep[-1] = alt
    return [r["name"] for r in keep]


def utility(row):
    """Minimize worst-seed scaled error times geometric mean of latency and KiB."""
    return float(row["ratio"] * np.sqrt(row["p95_ms"] * row["bytes"] / 1024))


def pareto(rows):
    valid = [r for r in rows if not r["rejected"]]

    def dominates(a, b):
        keys = ("ratio", "p95_ms", "bytes", "peak_gpu_bytes")
        if "lammps" in a.get("timing", {}):
            a = dict(a, drift=a["timing"]["lammps"]["drift_meV_atom"])
            b = dict(b, drift=b["timing"]["lammps"]["drift_meV_atom"])
            keys += ("drift",)
        return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)

    front = [r for r in valid if not any(dominates(other, r) for other in valid)]
    picks = {}
    if front:
        for label, metric in (
            ("fastest", "p95_ms"),
            ("accurate", "ratio"),
            ("smallest", "bytes"),
            ("memory", "peak_gpu_bytes"),
        ):
            picks[label] = min(front, key=lambda r: (r[metric], r["bytes"], r["name"]))[
                "name"
            ]
        if all("utility" in r for r in front):
            picks["utility"] = min(front, key=lambda r: (r["utility"], r["name"]))[
                "name"
            ]
        picks["balanced"] = min(
            front, key=lambda r: (r["ratio"] * r["p95_ms"], r["name"])
        )["name"]
    return dict(front=[r["name"] for r in front], recommendations=picks)
