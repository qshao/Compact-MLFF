"""Train only on archived MgCl2 pairs and report all adaptive policies without selection."""

import time
from dataclasses import asdict

import numpy as np

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import check_limits
from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.physics.projection import ridge_map
from compact_mlff.study.storage import read, sha256, write

from ..landscape.assemble import POINT
from . import cache
from .cache import OUT, POLICIES, ROOT
from .oracle import SOURCE, folds, load, oracle, replay, stats


def run():
    while not (OUT / "complete.json").exists():
        time.sleep(15)
    plan = read(OUT / "plan.json")
    if (
        plan["code"] != sha256(cache.__file__)
        or plan["kernel"] != sha256(cache.adaptive_response.__file__)
        or plan["order"] != list(POLICIES)
    ):
        raise ValueError("Changed adaptive kernel")
    hashes = read(OUT / "complete.json")

    def get(key):
        file = key + ".json"
        return read(OUT / "rows" / file, hashes[file])

    data, X, Y, P, fixed, keys, spec, _ = load()
    if plan["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Changed data order")
    groups = np.array([int(a.info["group_id"]) for a in data])
    sites = np.array([int(a.info["site"]) for a in data[::2]])
    dx = displacements(data)
    batch = [get(key) for key in plan["ids"]]
    states = np.stack([b["states"] for b in batch])
    v = np.stack([b["v"] for b in batch])
    contact = []
    for group, h in read(ROOT / "mgcl2" / "ready.json")["probes"].items():
        row = get("probe-" + group)
        if read(ROOT / "mgcl2" / "probes" / f"{group}.json", h)["id"] != row["id"]:
            raise ValueError("Wrong contact")
        contact.extend(row["v"])
    for i, mode in enumerate(POLICIES):
        Y[mode] = Y["formal"] - v[:, i]
        fixed[mode] = fixed["formal"] + np.array(contact)[:, i]
    names = [*POLICIES, "coupled8", "three"]
    targets = {k: Y[k] for k in names}
    D = replay(X, targets, P, fixed, keys, groups, spec)
    split = folds(groups)

    def metrics(d, mask):
        h = mask[::2]
        m = landscape(d[mask, 1:].reshape(mask.sum(), -1, 3), dx[h], sites[h])
        m.pop("stiffness_errors")
        m["energy_meV_atom"] = float(
            1000 * np.mean(d[mask, 0] ** 2) ** 0.5 / len(data[0])
        )
        return m

    report = {}
    norms = {}
    for mode, d in D.items():
        m = metrics(d, np.ones(len(data), bool))
        norms[mode] = norm = np.linalg.norm(d[:, 1:].reshape(len(data), -1, 3), axis=-1)
        i, j = np.unravel_index(norm.argmax(), norm.shape)
        report[mode] = {
            "all": m,
            "gates": check_limits(m, POINT),
            "worst": [data[i].info["config_id"], int(j)],
            "folds": [metrics(d, split == f) for f in np.unique(split)],
        }
        if mode not in POLICIES:
            old = read(SOURCE / "results.json")["models"][mode]["all"]
            for key, val in old.items():
                np.testing.assert_allclose(m[key], val, atol=1e-8)
        else:
            s = states[:, list(POLICIES).index(mode)]
            report[mode]["routing"] = {
                "active": float(s[:, 0].mean() / len(data[0])),
                "active_range": [int(s[:, 0].min()), int(s[:, 0].max())],
                "mean_gate": float(s[:, 1].mean() / len(data[0])),
                "peak_charge": float(s[:, 2].max()),
                "residual": float(s[:, 3].max()),
            }
        print(mode, m, flush=True)
    for mode in POLICIES:
        report[mode]["oracle20"] = oracle(norms[mode], norms["coupled8"], 0.2)
        report[mode]["atomic"] = stats(norms[mode])
    W, B = ridge_map(X, np.stack([Y[m] for m in POLICIES], axis=-1), spec["ridge"])
    for i, m in enumerate(POLICIES):
        w, b = W[:, i], B[i]
        if np.min(P @ w + fixed[m]) < 0.25:
            w, b = contact_fit(X, Y[m], spec["ridge"], P, fixed[m])
        write(
            OUT / f"{m}.json",
            {
                "mode": m,
                "policy": asdict(POLICIES[m]),
                "fit": {
                    **spec,
                    "mode": "formal",
                    "weights": w.tolist(),
                    "offset": b / len(data[0]),
                },
                "kernel": plan["kernel"],
                "min_contact": float((P @ w + fixed[m]).min()),
            },
        )
    write(
        OUT / "results.json",
        {
            "models": report,
            "cache": sha256(OUT / "complete.json"),
            "code": sha256(__file__),
            "plan": sha256(OUT / "plan.json"),
        },
    )


if __name__ == "__main__":
    run()
