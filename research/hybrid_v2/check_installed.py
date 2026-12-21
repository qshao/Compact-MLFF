"""Replay all development and independent MgCl2 predictions through the wheel."""

import argparse
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from ase import Atoms

from compact_mlff.physics.mgcl2 import MgCl2Calculator
from compact_mlff.study.storage import read

ROOT = Path(__file__).resolve().parent / "mg_campaign/evidence"


@lru_cache(maxsize=5)
def calculator(key, fold):
    return MgCl2Calculator(ROOT / f"fits/{key}/{fold}.json")


def check(key):
    errors = []
    for stage, predictions in [
        ("training", read(ROOT / f"fits/{key}/oof.json")["predictions"]),
        ("evaluation", read(ROOT / f"predictions/{key}.json")["values"]),
    ]:
        rows = read(ROOT / f"{stage}.json")["rows"]
        for row, target in zip(rows, predictions, strict=True):
            a = Atoms(
                numbers=row["numbers"],
                positions=row["positions"],
                cell=row["cell"],
                pbc=True,
            )
            a.calc = calculator(key, row["fold"] if stage == "training" else 4)
            d = np.r_[a.get_potential_energy(), a.get_forces().ravel()] - target
            errors.append(
                [abs(d[0]), np.linalg.norm(d[1:].reshape(-1, 3), axis=1).max()]
            )
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        result = np.array(pool.map(check, read(ROOT / "freeze.json")["models"]))
    if (
        result.shape != (16, 40, 2)
        or not np.isfinite(result).all()
        or result.max() > 1e-6
    ):
        raise ValueError(f"Frozen prediction mismatch {result.shape} {result.max()}")
    print(
        "640 predictions matched. Maximum cell energy and atomic force discrepancies",
        result.max(axis=(0, 1)),
    )
