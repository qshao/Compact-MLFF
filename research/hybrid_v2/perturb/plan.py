"""Freeze a 2x2 Mg-Cl distance by third-ion motion design in each outer fold."""

from itertools import product

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..ms8.plan import record
from ..robust_checks import moved
from ..routing.prepare import OUT as ROUTING
from ..switched.ordered import ROOT

OUT = ROOT.parent.parent / "perturb-001"
H = 0.035


def closest(a):
    d = a.get_all_distances(mic=True)
    z = a.numbers
    i, j = np.unravel_index(
        np.where((z[:, None] == 12) & (z[None, :] == 17), d, np.inf).argmin(), d.shape
    )
    return float(d[i, j]), int(i), int(j)


def design(parent, fold):
    r, i, j = closest(parent)
    dist = parent.get_distances(i, range(len(parent)), mic=True, vector=True)
    norms = np.linalg.norm(dist, axis=1)
    norms[[i, j]] = np.inf
    k = int(norms.argmin())
    unit = dist[k] / norms[k]
    group = int(parent.info["group_id"])
    rows = []
    for n, (s, t) in enumerate(product((-1, 1), repeat=2)):
        a, u = moved(parent, i, j, r + s * H)
        a.positions[k] += t * H * unit
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        if d.min() < 1.85 or abs(d[i, j] - r - s * H) > 1e-8:
            raise ValueError("Invalid probe")
        item = record(
            a,
            f"probe-{fold}-{n}",
            "training",
            group,
            int(parent.info["config_id"].split("-")[2]),
            "factorial",
            i,
        )
        item.update(
            parent=parent.info["config_id"],
            fold=fold,
            signs=[s, t],
            pair=[i, j],
            neighbor=k,
            radial=u.tolist(),
            direction=unit.tolist(),
            radius=r,
        )
        rows.append(item)
    return rows


def freeze():
    data = train("mgcl2")
    p = read(ROUTING / "protocol.json")
    if p["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Wrong archive")
    rows = []
    for fold in range(4):
        a = min(
            (a for a, k in zip(data, p["split"], strict=True) if k == fold), key=closest
        )
        rows.extend(design(a, fold))
        print(fold, a.info["config_id"], closest(a))
    write(
        OUT / "plan.json",
        {
            "code": sha256(__file__),
            "protocol": sha256(ROUTING / "protocol.json"),
            "prior": sha256(ROOT / "results.json"),
            "h": H,
            "rows": rows,
            "modes": ["short", "adaptive", "dense"],
            "fit": "ordered, same ridge, 12 additional frames per outer fit, paired differences at fixed other coordinate",
        },
    )


if __name__ == "__main__":
    freeze()
