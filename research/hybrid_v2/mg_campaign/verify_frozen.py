"""Recompute all 640 dense CPU predictions directly from the local evidence."""

import argparse
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from ase import Atoms

from compact_mlff.study.storage import read, sha256, write

from ..revisit.model import ModularHybrid
from . import replay

ROOT = Path(__file__).parent / "evidence"


@lru_cache(maxsize=8)
def calculator(path):
    return ModularHybrid(path, "cpu", shared=False)


def check(task):
    key, stage = task
    frames = read(ROOT / f"{stage}.json")["rows"]
    dev = stage == "training"
    if dev:
        predicted = read(ROOT / "fits" / key / "oof.json")["predictions"]
        folds = read(ROOT / "fits/results.json")[key]["folds"]
    else:
        predicted = read(ROOT / "predictions" / f"{key}.json")["values"]
    errors = []
    for row, expected in zip(frames, predicted, strict=True):
        k = row["fold"] if dev else 4
        if dev and row["seed"] not in folds[k]["held"]:
            raise ValueError("Wrong group")
        a = Atoms(
            numbers=row["numbers"],
            positions=row["positions"],
            cell=row["cell"],
            pbc=True,
        )
        a.calc = calculator(ROOT / "fits" / key / f"{k}.json")
        error = np.r_[a.get_potential_energy(), a.get_forces().ravel()] - expected
        if not np.isfinite(error).all():
            raise ValueError("Nonfinite prediction")
        errors.append(
            [
                abs(float(error[0])),
                float(np.linalg.norm(error[1:].reshape(-1, 3), axis=1).max()),
            ]
        )
    de, df = np.max(errors, axis=0)
    if de > 1e-6 or df > 1e-6:
        raise ValueError((key, stage, de, df))
    return {
        "model": key,
        "stage": stage,
        "count": len(errors),
        "energy": float(de),
        "force": float(df),
    }


def run(workers, path):
    replay.run(ROOT)
    models = read(ROOT / "freeze.json")["models"]
    tasks = [(k, s) for k in models for s in ("training", "evaluation")]
    with get_context("fork").Pool(workers) as pool:
        results = pool.map(check, tasks, chunksize=1)
    record = {
        "code": sha256(__file__),
        "manifest": sha256(ROOT / "manifest.json"),
        "records": results,
        "count": sum(r["count"] for r in results),
        "max_energy": max(r["energy"] for r in results),
        "max_vector": max(r["force"] for r in results),
    }
    print(record["count"], record["max_energy"], record["max_vector"])
    if path:
        write(path, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(args.workers, args.out)
