"""Cache held-melt grid derivatives before fitting. Verify against archived scans."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..revisit import scan
from .design import MODES
from .plan import OUT, PRIOR, ROUTING, moved, train

GRID = np.arange(145, 211, 5) / 100


def job(index):
    a = data[index]
    key = a.info["config_id"]
    path = OUT / "grid" / f"{index}.npz"
    path.parent.mkdir(exist_ok=True)
    meta = path.with_suffix(".json")
    if not meta.exists():
        names = []
        fold = p["split"][index]
        v0 = scan.vector(
            read(
                PRIOR / f"fold-{fold}-control.json",
                previous["control"]["folds"][fold]["model"],
            )
        )
        arrays = []
        for _, (i, j, u) in scan.geometries([a], [0])[1::3]:
            pair = a[i].symbol + a[j].symbol
            names.append(pair)
            M = np.stack([scan.derivative(moved(a, i, j, r)[0], i, j, u) for r in GRID])
            c = np.array(reference[key, pair, "control"]) - M @ v0
            for mode in MODES:
                model = read(
                    PRIOR / f"fold-{fold}-{mode}.json",
                    previous[mode]["folds"][fold]["model"],
                )
                np.testing.assert_allclose(
                    M @ scan.vector(model) + c,
                    reference[key, pair, mode],
                    atol=1e-6,
                    rtol=0,
                )
            arrays.append(np.c_[M, c])
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, M=arrays)
        tmp.replace(path)
        write(
            meta,
            {
                "hash": sha256(path),
                "pairs": names,
                "parent": key,
                "fold": fold,
                "index": index,
            },
        )
    record = read(meta)
    if sha256(path) != record["hash"]:
        raise ValueError("Changed grid")
    return record


def load():
    records = read(OUT / "grid.json")
    if records["code"] != sha256(__file__) or records["grid"] != GRID.tolist():
        raise ValueError("Changed scan")
    arrays = []
    for r in records["parents"]:
        path = OUT / "grid" / f"{r['index']}.npz"
        if sha256(path) != r["hash"]:
            raise ValueError("Changed grid")
        with np.load(path) as f:
            arrays.append(f["M"])
    return records["parents"], np.stack(arrays)


def score(grid, models):
    parents, M = grid
    v = np.stack([np.r_[scan.vector(m), 1] for m in models])

    def summary(w):
        f = np.einsum("ijkl,il->ijk", M, w)
        return {
            "terminal_min": float(f[:, :, 0].min()),
            "reversals": int((np.diff(f[:, :, :8], axis=2).max(-1) > 1e-7).sum()),
            "min_compressed": float(f[:, :, :8].min()),
            "paths": f.tolist(),
        }

    return {
        "held": summary(v[[r["fold"] for r in parents]]),
        "full": summary(np.repeat(v[-1:], len(parents), axis=0)),
    }


if __name__ == "__main__":
    data = train("mgcl2")
    p = read(ROUTING / "protocol.json")
    if p["ids"] != [a.info["config_id"] for a in data] or len(p["parents"]) != 13:
        raise ValueError("Changed contact set")
    previous = read(PRIOR / "results.json")
    reference = {
        (r["parent"], r["pair"], r["mode"]): r["forces"]
        for r in read(PRIOR / "scan.json")
    }
    with get_context("fork").Pool(10) as pool:
        result = pool.map(job, p["parents"])
    write(
        OUT / "grid.json",
        {
            "code": sha256(__file__),
            "prior": sha256(PRIOR / "scan.json"),
            "parents": result,
            "grid": GRID.tolist(),
            "scan": sha256(scan.__file__),
        },
    )
