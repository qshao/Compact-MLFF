"""Resolve the largest observed neighbor response at progressively smaller steps."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..robust_checks import moved
from .model import SwitchedHybrid
from .ordered import MODES, ROOT


def check(mode):
    m = next(
        x
        for x in read(ROOT / "expanded.json")
        if x["mode"] == mode
        and x["parent"] == target["parent"]
        and x["pair"] == target["pair"]
    )
    i, j = m["indices"]
    row = next(v for v in m["rows"] if v["r"] == point["r"])
    k = row["neighbor"]
    a = next(v for v in train("mgcl2") if v.info["config_id"] == m["parent"])
    bundle = read(ROOT / "results.json")[mode]
    fold = next(
        n for n, r in enumerate(bundle["folds"]) if int(a.info["group_id"]) in r["held"]
    )
    path = ROOT / f"fold-{fold}-{mode}.json"
    if sha256(path) != bundle["folds"][fold]["model"]:
        raise ValueError("Wrong calculator")
    b, u = moved(a, i, j, row["r"])
    b.info.clear()
    b.calc = SwitchedHybrid(path)
    unit = b.get_distance(i, k, mic=True, vector=True)
    unit /= np.linalg.norm(unit)
    origin = b.positions[k].copy()
    e = b.get_potential_energy()
    f = b.get_forces()
    signed = float((f[j] - f[i]) @ u / 2)
    np.testing.assert_allclose(
        [e, signed], [row["energy"], row["force"]], atol=1e-7, rtol=0
    )
    rows = []
    for h in [0.02, 0.01, 0.005, 0.002, 0.001, 0.0001]:
        values = []
        for sign in (-1, 1):
            b.positions[k] = origin + sign * h * unit
            delta = b.get_potential_energy() - e
            force = b.get_forces()
            values.append([float(delta), float((force[j] - force[i]) @ u / 2 - signed)])
        v = np.array(values)
        if h == 0.01:
            np.testing.assert_allclose(v, row["environment"], atol=1e-7)
        rows.append(
            {
                "h": h,
                "values": values,
                "neighbor_slope_error": float(
                    abs((v[1, 0] - v[0, 0]) / (2 * h) + f[k] @ unit)
                ),
                "pair_force_slope": float((v[1, 1] - v[0, 1]) / (2 * h)),
            }
        )
    return {"pair_force": signed, "neighbor_force": float(f[k] @ unit), "rows": rows}


if __name__ == "__main__":
    target, point = max(
        (
            (m, r)
            for m in read(ROOT / "expanded.json")
            for r in m["rows"]
            if "environment" in r
        ),
        key=lambda mr: max(abs(v[1]) for v in mr[1]["environment"]),
    )
    with get_context("fork").Pool(4) as pool:
        write(
            ROOT / "sensitivity.json",
            {
                "source": sha256(__file__),
                "parent": target["parent"],
                "indices": target["indices"],
                "distance": point["r"],
                "neighbor": point["neighbor"],
                "models": dict(zip(MODES, pool.map(check, MODES), strict=True)),
            },
        )
