"""Repeat equal-budget contact replacements with whole-melt exclusion."""

import numpy as np

from compact_mlff.study.storage import sha256, write

from .curve_data import HERE, arrays, matrix, train
from .curve_fit import targets
from .pilot import contacts, frames
from .selection_audit import BASES, DEST, equations, gram, solution


def run():
    data = train("nacl")
    D, Y = arrays("nacl", data)
    X = D[:, :, :702]
    y = targets(D, Y)["local"]
    groups = np.array([a.info["group_id"] for a in data], int)
    comp = np.array([a.info["variant"] == "compressed" for a in data])
    normal = np.array([a.info["variant"] == "original" for a in data])
    rng = np.random.default_rng(20261220)
    records = {}
    for parent, role in [(7402, "train"), (7403, "train"), (7404, "validation")]:
        probes = [
            r
            for r in contacts(frames(role), role)
            if int(r[0].info["group_id"]) == parent
        ]
        if len(probes) != 3:
            raise ValueError("Unexpected probes")
        test = np.stack([matrix("nacl", a) for a, *_ in probes])
        ref = np.stack([a.get_forces() for a, *_ in probes])
        old = np.flatnonzero((groups != parent) & ~comp)
        added = np.flatnonzero((groups != parent) & comp)
        if len(added) != (6 if parent == 7404 else 3):
            raise ValueError("Wrong contact budget")
        G, b = gram(X, y, old)
        ga, ba = gram(X, y, added)
        result = []
        for rep in range(21):
            drop = (
                rng.choice(
                    np.flatnonzero(normal & (groups != parent)),
                    len(added),
                    replace=False,
                )
                if rep
                else np.array([], int)
            )
            if rep:
                gd, bd = gram(X, y, drop)
                idx = np.r_[np.setdiff1d(old, drop), added]
                eq = equations(X, y, idx, G + ga - gd, b + ba - bd)
            else:
                idx = old
                eq = equations(X, y, idx, G, b)
            if len(idx) != len(old) or np.any(groups[idx] == parent):
                raise ValueError("Invalid comparison")
            row = {"drop": drop.tolist()}
            for k in BASES:
                w, _ = solution(eq, k, 0.0001)
                forces = (test[:, 1:, :k] @ w + test[:, 1:, 702]).reshape(ref.shape)
                errs = np.linalg.norm(forces - ref, axis=-1)
                sep = [
                    float((f[j] - f[i]) @ u / 2)
                    for f, (_, i, j, u) in zip(forces, probes, strict=True)
                ]
                row[str(k)] = {
                    "max": float(errs.max()),
                    "per_distance": errs.max(1).tolist(),
                    "separation": sep,
                }
            result.append(row)
        records[str(parent)] = {
            "n": len(old),
            "probe_ids": [a.info["config_id"] for a, *_ in probes],
            "base": result[0],
            "swaps": result[1:],
        }
        print(parent, len(old), flush=True)
    write(
        DEST / "contacts.json",
        {
            "source": sha256(__file__),
            "protocol": sha256(HERE / "SELECTION_AUDIT.md"),
            "parents": records,
        },
    )


if __name__ == "__main__":
    run()
