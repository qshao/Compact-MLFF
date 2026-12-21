"""CPU replay to identify the first rejected molecular contact during packing relaxation."""

import os
import sys

import numpy as np
from ase.optimize import FIRE

from liquid import INPUT, distances, load
from salt_common import MPA, MPA_HASH, OUT, read, sha256, write
from solvent import Topology


def inspect(seed, calc):
    root = INPUT / "emim-tfsi" / str(seed)
    a = load(root / "cell.extxyz")
    top = Topology(a, read(root / "manifest.json"))
    a.calc = calc
    opt = FIRE(a, maxstep=0.025, logfile=None)
    out = []
    mask = top.inter & ~top.H[:, None] & ~top.H[None, :]

    def monitor():
        d = distances(a.positions, top.L)
        i, j = np.unravel_index(np.where(mask, d, np.inf).argmin(), d.shape)
        r = {
            "step": opt.nsteps,
            "first": int(i),
            "second": int(j),
            "elements": [a[i].symbol, a[j].symbol],
            "fragments": [int(top.f[i]), int(top.f[j])],
            "distance": float(d[i, j]),
            "max_force": float(np.linalg.norm(a.get_forces(), axis=1).max()),
        }
        print(seed, r)
        out.append(r)
        top.check(a.positions)

    opt.attach(monitor, interval=5)
    try:
        passed = opt.run(fmax=0.45, steps=500)
        reason = "relaxed" if passed else "iteration limit"
    except ValueError as exc:
        reason = str(exc)
    write(
        OUT.parent / f"diagnostics/tfsi-{seed}.json",
        {"log": out, "stop": reason, "mpa": MPA_HASH},
    )


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from mace.calculators import MACECalculator

    if sha256(MPA) != MPA_HASH:
        raise ValueError("Invalid teacher")
    calc = MACECalculator(model_paths=str(MPA), device="cpu", default_dtype="float32")
    for k in sys.argv[2:]:
        inspect(int(k), calc)
