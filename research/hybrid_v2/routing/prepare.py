"""Nested melt splits for training a label-free MgCl2 routing policy."""

from itertools import combinations

import numpy as np

from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.physics.projection import ridge_map
from compact_mlff.study.storage import read, sha256, write

from ..adaptive.cache import OUT as CACHE
from ..adaptive.cache import ROOT
from ..adaptive.oracle import folds, load

OUT = CACHE.parent / "routing-001"


def store(key, **arrays):
    p = OUT / (key + ".npz")
    if not p.exists():
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(p)
    write(OUT / (key + ".json"), {"hash": sha256(p)})


def fetch(key):
    p = OUT / (key + ".npz")
    if sha256(p) != read(OUT / (key + ".json"))["hash"]:
        raise ValueError("Changed training artifact")
    return np.load(p, allow_pickle=False)


def run():
    data, X, Y, P, fixed, keys, spec, _ = load()
    hashes = read(CACHE / "complete.json")

    def get(key):
        f = key + ".json"
        return read(CACHE / "rows" / f, hashes[f])

    plan = read(CACHE / "plan.json")
    ids = [a.info["config_id"] for a in data]
    if plan["ids"] != ids or plan["order"][0] != "light":
        raise ValueError("Changed archive")
    groups = np.array([int(a.info["group_id"]) for a in data])
    split = folds(groups)
    y = Y["formal"] - np.stack([get(key)["v"][0] for key in ids])
    contacts = []
    parents = []
    for key, h in read(ROOT / "mgcl2" / "ready.json")["probes"].items():
        p = get("probe-" + key)
        if p["id"] != read(ROOT / "mgcl2" / "probes" / f"{key}.json", h)["id"]:
            raise ValueError("Contact mismatch")
        parents.append(ids.index(p["id"]))
        contacts.extend(p["v"])
    c = fixed["formal"] + np.array(contacts)[:, 0]
    write(
        OUT / "protocol.json",
        {
            "code": sha256(__file__),
            "ids": ids,
            "spec": spec,
            "groups": groups.tolist(),
            "split": split.tolist(),
            "parents": parents,
            "light": sha256(CACHE / "complete.json"),
        },
    )
    if not np.array_equal(split[::2], split[1::2]) or len(np.unique(split)) != 4:
        raise ValueError("Invalid groups")
    store("design", X=X, y=y, P=P, c=c, keys=keys)
    targets = np.stack([y, Y["coupled8"]], axis=-1)
    constants = np.stack([c, fixed["coupled8"]], axis=-1)
    for count in (1, 2):
        for held in combinations(range(4), count):
            key = "omit" + "".join(map(str, held))
            if (OUT / (key + ".json")).exists():
                continue
            test = np.isin(split, held)
            if set(groups[test]) & set(groups[~test]):
                raise ValueError("Leakage")
            used = np.isin(keys, groups[~test])
            A = X[~test]
            W, B = ridge_map(A, targets[~test], spec["ridge"])
            for m in range(2):
                if np.min(P[used] @ W[:, m] + constants[used, m]) < 0.25:
                    W[:, m], B[m] = contact_fit(
                        A,
                        targets[~test, :, m],
                        spec["ridge"],
                        P[used],
                        constants[used, m],
                    )
            d = X[test] @ W - targets[test]
            d[:, 0] += B
            store(key, indices=np.flatnonzero(test), errors=d)
            print(key, flush=True)
    write(OUT / "ready.json", {"protocol": sha256(OUT / "protocol.json")})


if __name__ == "__main__":
    run()
