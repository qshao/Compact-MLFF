"""Whole-melt, training-only comparison with common local features and loss."""

import time

import numpy as np

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import check_limits
from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.physics.projection import ridge_map
from compact_mlff.study.storage import read, sha256, write

from ..auto_search import target_indices
from ..curve_fit import folds
from ..landscape.assemble import POINT
from ..ms8 import refit
from . import cache
from .cache import MODES, OUT, ROOT


def load():
    plan = read(OUT / "plan.json")
    if (
        plan["model"] != sha256(cache.ionic_response.__file__)
        or plan["source"] != sha256(cache.__file__)
        or list(MODES) != plan["modes"]
    ):
        raise ValueError("Changed solver")
    hashes = read(OUT / "complete.json")

    def row(key):
        file = key + ".json"
        return read(OUT / "rows" / file, hashes[file])

    name = "mgcl2"
    data, X, T, P = refit.base(name)
    ids = [a.info["config_id"] for a in data]
    if ids != plan["frames"]:
        raise ValueError("Frame order")
    extra = [row(key) for key in ids]
    V = np.stack([r["v"] for r in extra]).transpose(0, 2, 1)
    checks = np.stack([r["check"] for r in extra]).max(0)
    # refit.base already updated the three-step column. Match its reference in
    # both formal and field columns, including the corresponding contact rows.
    for i, key in enumerate(ids):
        T[i, :, 1:3] -= np.asarray(read(refit.BASE / "direct" / f"{key}.json"))[:, None]
    keys = []
    contacts = []
    folder = ROOT / name
    for key, h in read(folder / "ready.json")["probes"].items():
        rec = read(folder / "probes" / f"{key}.json", h)
        values = row("probe-" + key)
        if rec["id"] != values["id"] or len(rec["rows"]) != len(values["v"]):
            raise ValueError("Contact provenance")
        contacts.extend(values["v"])
        keys.extend([int(key)] * len(rec["rows"]))
        delta = read(refit.BASE / "direct" / f"contact-{key}.json")
        P[len(keys) - len(delta) : len(keys), 703:705] += np.asarray(delta)[:, None]
    spec = refit.model(name, "previous")
    Y = {}
    fixed = {}
    for mode in ("local", "formal", "direct", "three"):
        cols = target_indices(name, mode, spec["decay"])
        v = np.r_[1.0, spec["amplitudes"]]
        Y[mode] = T[:, :, cols] @ v
        fixed[mode] = P[:, 702:][:, cols] @ v
    for i, mode in enumerate(MODES):
        Y[mode] = Y["formal"] - V[:, :, i]
        fixed[mode] = fixed["formal"] + np.array(contacts)[:, i]
    Y["uncoupled2"] = Y["dipole"] - V[:, :, 0]
    fixed["uncoupled2"] = fixed["dipole"] + np.array(contacts)[:, 0]
    return data, X, Y, P[:, :702], fixed, np.array(keys), spec, checks


def run():
    while not (OUT / "complete.json").is_file():
        time.sleep(15)
    data, X, Y, P, fixed, keys, spec, checks = load()
    groups = np.array([int(a.info["group_id"]) for a in data])
    block = folds(groups)
    sites = np.array([int(a.info["site"]) for a in data[::2]])
    dx = displacements(data)
    if set(groups) != set(keys) or not np.array_equal(groups[::2], groups[1::2]):
        raise ValueError("Group mismatch")
    for i, s in enumerate(sites):
        a, b = data[2 * i : 2 * i + 2]
        if a.numbers[s] != 12 or b.info["site"] != s or np.linalg.norm(dx[i, s]) > 1e-6:
            raise ValueError("Invalid probe")
    results = {m: {"folds": []} for m in Y}
    errors = {m: np.full_like(y, np.nan) for m, y in Y.items()}

    def metrics(d, test):
        p = test[::2]
        m = landscape(d[:, 1:].reshape(len(d), -1, 3), dx[p], sites[p])
        m.pop("stiffness_errors")
        m["energy_meV_atom"] = float(1000 * np.mean(d[:, 0] ** 2) ** 0.5 / len(data[0]))
        return m

    for f in np.unique(block):
        test = block == f
        probes = np.isin(keys, groups[~test])
        Xf = X[~test]
        W, B = ridge_map(
            Xf, np.stack([y[~test] for y in Y.values()], axis=-1), spec["ridge"]
        )
        for i, (m, y) in enumerate(Y.items()):
            w, b = W[:, i], B[i]
            rows = P[probes]
            constant = fixed[m][probes]
            if np.min(rows @ w + constant) < 0.25:
                w, b = contact_fit(Xf, y[~test], spec["ridge"], rows, constant)
            d = X[test] @ w - y[test]
            d[:, 0] += b
            errors[m][test] = d
            results[m]["folds"].append(
                {
                    "held": np.unique(groups[test]).tolist(),
                    "min_contact": float((rows @ w + constant).min()),
                    "metrics": metrics(d, test),
                }
            )
        print("Complete fold", f, flush=True)
    for m, d in errors.items():
        r = results[m]
        r["all"] = metrics(d, np.ones(len(data), bool))
        r["gates"] = check_limits(r["all"], POINT)
        norm = np.linalg.norm(d[:, 1:].reshape(len(data), -1, 3), axis=-1)
        i, j = np.unravel_index(norm.argmax(), norm.shape)
        r["worst"] = [data[i].info["config_id"], int(j), data[i][j].symbol]
        r["wins_vs_three"] = sum(
            a["metrics"]["response"] < b["metrics"]["response"]
            for a, b in zip(r["folds"], results["three"]["folds"], strict=True)
        )
        print(
            m,
            r["all"]["response"],
            r["all"]["rmse"],
            r["all"]["max"],
            r["wins_vs_three"],
            flush=True,
        )
    prior = read(refit.HERE / "landscape" / "loss.json")["models"]["baseline"]
    for key, val in prior["all"].items():
        np.testing.assert_allclose(results["three"]["all"][key], val, atol=1e-8)
    for a, b in zip(prior["folds"], results["three"]["folds"], strict=True):
        if a["held"] != b["held"]:
            raise ValueError("Changed split")
    write(
        OUT / "results.json",
        {
            "models": results,
            "checks": dict(zip(MODES, checks.tolist(), strict=True)),
            "spec": spec,
            "code": sha256(__file__),
            "cache": sha256(OUT / "complete.json"),
            "plan": sha256(OUT / "plan.json"),
        },
    )


if __name__ == "__main__":
    run()
