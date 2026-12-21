"""Reacquire NaCl subsets after correcting the short-range prior."""

import numpy as np
from scipy.spatial.distance import cdist

from compact_mlff.study.storage import read, sha256, write

from .curve_data import arrays, train
from .ms8_replay import batch, diagnostics
from .refine import ROOT, descriptor, evaluate, field, select


def run():
    old = ROOT / "nacl"
    out = ROOT / "nacl-quarter"
    plan = read(old / "plan.json")
    data = train("nacl")[46:]
    if plan["inputs"]["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Pool changed")
    previous = read(old / "complete.json")
    write(
        out / "plan.json",
        {
            "source": sha256(__file__),
            "previous": sha256(old / "complete.json"),
            "plan": sha256(old / "plan.json"),
            "core_scale": 0.25,
        },
    )
    D, Y = arrays("nacl", data)
    X = D[:, None, :, :702]
    y = (Y - 0.25 * D[:, :, 702])[:, None, :]
    groups = np.array([int(a.info["group_id"]) for a in data])
    cost = np.array(plan["cost"])
    geometry = np.stack([descriptor(a) for a in data])
    raw = cdist(geometry, geometry)
    features = np.c_[
        geometry,
        np.stack(
            [
                np.percentile(np.linalg.norm(field(a), axis=1), [50, 95, 100])
                for a in data
            ]
        ),
    ]
    J = (
        X[:, :, 1:]
        @ (np.random.default_rng(20261220).normal(size=(702, 32)) / np.sqrt(32))
    ).reshape(len(X), -1, 32)
    info = J.transpose(0, 2, 1) @ J
    for i, held in enumerate(np.array_split(np.unique(groups), 3)):
        test = np.flatnonzero(np.isin(groups, held))
        pool = np.flatnonzero(~np.isin(groups, held))
        z = features / features[pool].std(0).clip(0.01)
        dist = cdist(z, z)
        for seed in (71, 82, 93):
            key = f"{i}-{seed}.json"
            if (out / key).exists():
                continue
            rows = {}
            for method, prior in read(old / key, previous[key]).items():
                idx = np.array(prior["full"]["units"])
                if method in ("physics", "cost", "uncertainty", "combined"):
                    idx = idx[:32]
                    for _ in range(4):
                        if method in ("physics", "cost"):
                            idx = select(
                                method,
                                X,
                                y,
                                idx,
                                pool,
                                groups,
                                None,
                                dist,
                                cost,
                                None,
                                info,
                                8,
                            )
                        else:
                            u, r = diagnostics(X, y, idx, groups, raw)
                            idx = np.r_[
                                idx,
                                batch(
                                    method, idx, pool, 8, raw, None, info, u, r, None
                                ),
                            ]
                if len(np.unique(idx)) != 64 or not np.isin(idx, pool).all():
                    raise ValueError("Invalid selection")
                limited = idx[np.cumsum(cost[idx]) <= plan["limit"]]
                rows[method] = {
                    k: evaluate(X, y, ids, test, None, cost)
                    for k, ids in (("full", idx), ("limited", limited))
                }
            write(out / key, rows)
            print(key, flush=True)
    write(out / "complete.json", {p.name: sha256(p) for p in out.glob("[0-2]-*.json")})


if __name__ == "__main__":
    run()
