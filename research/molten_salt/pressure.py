"""Frozen-teacher pressure trends on stored NVT frames, separate from DFT."""

import sys

import numpy as np
from ase import units

from salt_common import BRANCHES, MPA, MPA_HASH, OUT, lease, others, sha256, write
from selection import frame, pool


def run(gpu):
    from mace.calculators import MACECalculator

    if sha256(MPA) != MPA_HASH:
        raise ValueError("Wrong teacher")
    calc = MACECalculator(
        model_paths=str(MPA), device="cuda", default_dtype="float64", enable_cueq=True
    )
    for seed in BRANCHES:
        path = OUT / "md" / str(seed) / "pressure.json"
        if path.exists():
            continue
        records = []
        for row in list(pool(seed).values())[::5]:
            if others(gpu):
                raise SystemExit(75)
            a = frame(row)
            a.calc = calc
            stress = a.get_stress(voigt=False)
            # Temperature stores twice the kinetic energy divided by 3Nk_B.
            p = (
                len(a) * units.kB * row["T"] / a.get_volume() - np.trace(stress) / 3
            ) / units.GPa
            records.append([row["step"], float(p)])
        blocks = np.array(records)[:, 1].reshape(4, -1).mean(1)
        write(
            path,
            {
                "samples_GPa": records,
                "block_GPa": blocks.tolist(),
                "mean_GPa": float(blocks.mean()),
            },
        )
        print(seed, blocks, flush=True)


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    with lease(gpu):
        run(gpu)
