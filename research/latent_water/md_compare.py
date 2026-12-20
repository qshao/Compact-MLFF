"""Paired NVE endpoints with model-level restart records."""

import sys
from pathlib import Path

import numpy as np
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

from lammps_water import run

with device(0):
    folder = Path("runs") / sys.argv[1]
    for mode in ("reference", "eager", "graph", "resident"):
        dest = folder / mode
        if not (dest / "results.json").exists():
            if dest.exists():
                dest.rename(
                    dest.with_name(
                        mode + "-incomplete-" + str(len(list(folder.iterdir())))
                    )
                )
            run(dest, mode)
    ref = np.load(folder / "reference/positions.npy")
    results = {}
    for mode in ("reference", "eager", "graph", "resident"):
        dest = folder / mode
        diff = float(np.max(abs(np.load(dest / "positions.npy") - ref)))
        if not diff < 1.0e-7:
            raise ValueError(f"Endpoint mismatch {mode} {diff}")
        results[mode] = {**read(dest / "results.json"), "max_dx": diff}
    write(folder / "compare.json", results)
