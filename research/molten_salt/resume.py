"""Resume verified MS2 confirmation and independent endpoint checks."""

import sys

from pipeline import task
from salt_common import OUT, read, sha256
from transfer_data import MIX

if __name__ == "__main__":
    gpu = int(sys.argv[1])
    if gpu == 0:
        folder = OUT / "ms2"
        frozen = read(folder / "freeze.json")
        if (
            not frozen["passed"]
            or sha256(folder / "local.json") != frozen["parameters"]
        ):
            raise ValueError("Invalid freeze")
        for size in (64, 128, 256, 512, 1024):
            if (
                read(folder / f"lammps/{size}/local/result.json")["checkpoint"]
                != frozen["parameters"]
            ):
                raise ValueError("Missing MD")
        task(gpu, "qualify", "score", mace=True)
        task(gpu, "repeat_melt", *MIX, "mgcl2", mace=True)
    task(gpu, "stages_qe", "licl-100" if gpu == 0 else "licl-000")
    task(gpu, "dispatch")
