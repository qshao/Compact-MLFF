"""One geometry-only matched batch, grouped by melt throughout."""

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .. import label256
from ..curve_data import train
from ..ms8.plan import atoms, record
from ..perturb.plan import OUT as CORNERS
from ..perturb.plan import ROUTING
from ..revisit.fit import OUT as PRIOR
from ..robust_checks import moved
from ..selection_audit import fingerprint

OUT = PRIOR.parent.parent / "mg-campaign-001"
END = 1797889430
SEEDS = (9791, 9792, 9793)
TIMES = (11000, 13500, 16500, 19000)


def nearest(a):
    d = a.get_all_distances(mic=True)
    mg = a.numbers == 12
    i, j = np.unravel_index(
        np.where(np.triu(mg[:, None] & mg[None, :], 1), d, np.inf).argmin(), d.shape
    )
    return float(d[i, j]), int(i), int(j)


def compressed(a, r):
    d, i, j = nearest(a)
    if d <= r:
        raise ValueError("Already inside target")
    b, u = moved(a, i, j, r)
    sep = b.get_all_distances(mic=True)
    np.fill_diagonal(sep, np.inf)
    if sep.min() < 1.85:
        raise ValueError("Secondary contact")
    return b, {"pair": [i, j], "radial": u.tolist(), "before": d, "after": r}


def training():
    data = train("mgcl2")
    p = read(ROUTING / "protocol.json")
    if p["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Archive order")
    known = {fingerprint(a) for a in data}
    known.update(fingerprint(atoms(r)) for r in read(CORNERS / "plan.json")["rows"])
    rows = []
    for fold in range(4):
        for n in range(2):
            seed = 9201 + fold + 4 * n
            if set(np.array(p["split"])[np.array(p["groups"]) == seed]) != {fold}:
                raise ValueError("Split")
            a, snapshots, _ = label256.source("mgcl2", seed)
            old = [
                r["step"]
                for r in read(label256.BASE / "plans" / f"{seed}.json")["items"]
            ]
            radius = (2.40, 2.60)[n]
            pool = []
            for snapshot in snapshots:
                t = snapshot["step"]
                if min(abs(step - t) for step in old) < 300:
                    continue
                a.positions[:] = snapshot["x"]
                a.wrap()
                try:
                    b, meta = compressed(a, radius)
                except ValueError:
                    continue
                if min(meta["before"] - radius, 3.8 - meta["before"]) <= 0:
                    continue
                pool.append((meta["before"], t, a.copy(), b, meta))
            _, step, base, stress, meta = min(pool, key=lambda x: (x[0], x[1]))
            for arm, obj in [("ordinary", base), ("targeted", stress)]:
                fp = fingerprint(obj)
                if fp in known:
                    raise ValueError("Duplicate")
                known.add(fp)
                row = record(obj, f"mg-{seed}-{step}-{arm}", arm, seed, step, arm)
                row.update(fold=fold, **meta)
                rows.append(row)
            print(seed, step, meta["before"], radius)
    return rows


if __name__ == "__main__":
    write(
        OUT / "training.json",
        {
            "rows": training(),
            "source": sha256(__file__),
            "end": END,
            "prior": sha256(PRIOR / "results.json"),
            "seeds": list(SEEDS),
            "times": list(TIMES),
            "stress": [2.45, 2.65, 2.45, 2.65],
            "analysis": sha256(__file__.replace("plan.py", "PROTOCOL.md")),
        },
    )
