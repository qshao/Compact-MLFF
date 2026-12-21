"""Supplementary Na–Na diagnostic outside MS1 and outside the sealed test."""

import sys

import numpy as np
from ase.io import read as load

from audit_qe import audit
from nacl_package import PACKAGE, predict, retrieve
from reference import BASE, point, recipe
from salt_common import OUT, lease, read, sha256, write

SOURCE = ("7402-13150", "7403-16750")
DISTANCES = (2.1, 1.92, 1.82)
DEST = OUT / "ms2/stress"


def compress(a, r):
    d = a.get_all_distances(mic=True)
    mask = (d > 0) & (a.numbers[:, None] == 11) & (a.numbers[None, :] == 11)
    i, j = np.unravel_index(np.argmin(np.where(mask, d, np.inf)), d.shape)
    u = a.get_distance(i, j, mic=True, vector=True) / d[i, j]
    b = a.copy()
    b.positions[i] += 0.5 * (d[i, j] - r) * u
    b.positions[j] -= 0.5 * (d[i, j] - r) * u
    if abs(b.get_distance(i, j, mic=True) - r) > 1e-6:
        raise ValueError("Bad distance")
    return b, i, j, u


def run(gpu):
    m = retrieve()
    frames = {a.info["config_id"]: a for a in load(PACKAGE / "train.extxyz", ":")}
    write(
        DEST / "protocol.json",
        {
            "training_sources": SOURCE,
            "distance_A": DISTANCES,
            "model": sha256(PACKAGE / "local.json"),
            "role": "diagnostic_only",
            "code": sha256(__file__),
        },
    )
    if not read(OUT / "pilot/decision.json")["passed"]:
        raise ValueError("Invalid reference")
    out = {}
    for key in SOURCE:
        a = frames[key]
        if a.info["role"] != "train":
            raise ValueError("Invalid parent")
        e0, _ = predict(a, m)
        records = []
        for r in DISTANCES:
            b, i, j, u = compress(a, r)
            path = DEST / key / str(r)
            e, f = predict(b, m)
            with lease(gpu):
                ref = point(b, path, BASE, profile=recipe(BASE), timeout=3600)
            write(path / "audit.json", audit(path))
            g = np.asarray(ref["forces"])

            def projection(v, i=i, j=j, u=u):
                return float(0.5 * (v[j] - v[i]) @ u)

            record = {
                "r_A": r,
                "predicted_eV_A": projection(f),
                "qe_eV_A": projection(g),
                "predicted_change_eV": e - e0,
                "qe_change_eV": ref["energy"] - a.get_potential_energy(),
                "receipt": sha256(path / "result.json"),
            }
            records.append(record)
            print(key, record)
        out[key] = records
    write(DEST / "comparison.json", out)


if __name__ == "__main__":
    run(int(sys.argv[1]))
