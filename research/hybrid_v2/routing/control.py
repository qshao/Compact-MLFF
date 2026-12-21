"""Measure the species-balanced ablation using the original grouped objective."""

import time

import numpy as np

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import check_limits
from compact_mlff.study.storage import read, write

from ..landscape.assemble import POINT
from .features import target, train
from .prepare import OUT, fetch
from .score import profile


def run():
    while not (OUT / "balanced.json").exists():
        time.sleep(10)
    protocol = read(OUT / "protocol.json")
    split = np.array(protocol["split"])
    groups = np.array(protocol["groups"])
    data = train("mgcl2")
    sites = [int(a.info["site"]) for a in data[::2]]
    gain = target(split, 4)
    with fetch("design") as raw:
        X, y, P, c, keys = (raw[k] for k in ("X", "y", "P", "c", "keys"))
    with fetch("balanced") as raw:
        values, flags = raw["values"], raw["flags"]
    err = np.full_like(y, np.nan)
    states = np.zeros_like(gain, dtype=bool)
    rows = []
    for outer in range(4):
        test = split == outer
        use = np.isin(keys, groups[~test])
        v = values[:, :, outer * 2 : outer * 2 + 2]
        d = v[: len(data)]
        W, B, choices = profile(
            X[~test],
            y[~test],
            P[use],
            c[use],
            d[~test],
            v[len(data) :, 0][use],
            protocol["spec"]["ridge"],
        )
        i = min(range(2), key=lambda j: choices[j]["objective"])
        amp = choices[i]["amplitude"]
        err[test] = X[test] @ W[:, i + 1] - y[test] + amp * d[test, :, i]
        err[test, 0] += B[i + 1]
        states[test] = flags[: len(data), outer][test] & (amp > 0)
        rows.append(
            {
                "outer": outer,
                "choices": choices,
                "width_index": i,
                "active": float(states[test].mean()),
            }
        )
    m = landscape(err[:, 1:].reshape(len(data), -1, 3), displacements(data), sites)
    m.pop("stiffness_errors")
    m["energy_meV_atom"] = float(np.mean(err[:, 0] ** 2) ** 0.5 * 1000 / 96)
    z = np.stack([a.numbers for a in data])
    result = {
        "folds": rows,
        "all": m,
        "gates": check_limits(m, POINT),
        "active": float(states.mean()),
        "Mg": float(states[z == 12].mean()),
        "Cl": float(states[z == 17].mean()),
        "gain": float(gain[states].mean()) if states.any() else None,
    }
    write(OUT / "control.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    run()
