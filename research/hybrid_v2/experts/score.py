"""Melt-blocked refits using training rows only."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import check_limits
from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.study.storage import read, sha256, write

from ..ionic_response.compare import OUT as PRIOR
from ..ionic_response.compare import load
from ..landscape.assemble import POINT
from . import cache
from .cache import OUT, ROUTING, ex, ionic_response


def design():
    plan = read(OUT / "plan.json")
    for key, path in [
        ("protocol", ROUTING / "protocol.json"),
        ("kernel", ex.__file__),
        ("cache", cache.__file__),
        ("solver", ionic_response.__file__),
    ]:
        if plan[key] != sha256(path):
            raise ValueError(key)
    p = read(ROUTING / "protocol.json")
    values = []
    checks = []
    for k, h in enumerate(read(OUT / "complete.json")):
        path = OUT / f"part-{k}.npz"
        if sha256(path) != h:
            raise ValueError("Checkpoint mismatch")
        with np.load(path) as r:
            values.extend(r["v"])
            checks.extend(r["checks"])
    data, X, Y, P, fixed, keys, spec, _ = load()
    n = len(data)
    if (
        p["ids"] != [a.info["config_id"] for a in data]
        or spec != p["spec"]
        or not np.array_equal(np.repeat(np.array(p["groups"])[p["parents"]], 9), keys)
    ):
        raise ValueError("Inconsistent protocol")
    v = np.stack(values[:n])
    probes = np.stack(values[n:])[:, 0]
    np.testing.assert_allclose(v[:, :, 2], Y["formal"] - Y["coupled8"], atol=1e-8)
    np.testing.assert_allclose(
        probes[:, 2], fixed["coupled8"] - fixed["formal"], atol=1e-8
    )
    return (
        data,
        X,
        Y["formal"],
        P,
        fixed["formal"],
        keys,
        p,
        v,
        probes,
        np.max(checks, axis=0),
    )


def arrays(mode, raw):
    _, X, y, P, c, _, _, v, probes, _ = raw
    slot, idx = {
        "control": (2, slice(0, 0)),
        "compression": (0, slice(4, 13)),
        "electrostatic": (1, slice(0, 0)),
        "coordination": (2, slice(13, None)),
        "combined": (3, slice(4, None)),
    }[mode]
    return (
        np.concatenate([X, v[:, :, idx]], 2),
        y - v[:, :, slot],
        np.c_[P, probes[:, idx]],
        c + probes[:, slot],
    )


def fit(mode):
    data, _, _, _, _, keys, p, *_ = raw
    X, y, P, c = arrays(mode, raw)
    block = np.array(p["split"])
    groups = np.array(p["groups"])
    dx = displacements(data)
    sites = np.array([a.info["site"] for a in data[::2]])

    def metrics(d, test):
        m = landscape(d[:, 1:].reshape(len(d), -1, 3), dx[test[::2]], sites[test[::2]])
        m.pop("stiffness_errors")
        m["energy_meV_atom"] = 1000 * float(np.mean(d[:, 0] ** 2) ** 0.5) / len(data[0])
        return m

    errors = np.full_like(y, np.nan)
    folds = []
    for k in range(5):
        test = block == k
        probes = np.isin(keys, groups[~test])
        if set(groups[test]) & set(groups[~test]):
            raise ValueError("Group leakage")
        w, b = contact_fit(X[~test], y[~test], p["spec"]["ridge"], P[probes], c[probes])
        margin = P @ w + c
        if k == 4:
            break
        d = X[test] @ w - y[test]
        d[:, 0] += b
        errors[test] = d
        folds.append(
            {
                "held": np.unique(groups[test]).tolist(),
                "metrics": metrics(d, test),
                "train_min": float(margin[probes].min()),
                "unseen_min": float(margin[~probes].min()),
                "unseen_below_margin": int((margin[~probes] < 0.25 - 1e-5).sum()),
            }
        )
    m = metrics(errors, np.ones(len(data), bool))
    atom = np.linalg.norm(errors[:, 1:].reshape(len(data), -1, 3), axis=2)
    i, j = np.unravel_index(atom.argmax(), atom.shape)
    bundle = OUT / f"model-{mode}.json"
    write(
        bundle,
        {
            "mode": mode,
            "kernel": sha256(ex.__file__),
            "solver": sha256(ionic_response.__file__),
            "fit": {
                **p["spec"],
                "mode": "formal",
                "offset": float(b / len(data[0])),
                "weights": w[:702].tolist(),
            },
            "extra": w[702:].tolist(),
        },
    )
    print(mode, m["rmse"], m["max"], m["response"], flush=True)
    return {
        "all": m,
        "folds": folds,
        "worst": [p["ids"][i], int(j)],
        "gates": check_limits(m, POINT),
        "model": sha256(bundle),
        "all_fit_min": float(margin.min()),
    }, atom


def run():
    global raw
    raw = design()
    names = ["control", *ex.MODES]
    with get_context("fork").Pool(5) as pool:
        out = pool.map(fit, names)
    models = {k: r for k, (r, _) in zip(names, out, strict=True)}
    prior = read(PRIOR / "results.json")["models"]["coupled8"]
    for key, v in prior["all"].items():
        np.testing.assert_allclose(models["control"]["all"][key], v, atol=1e-8)
    for a, b in zip(prior["folds"], models["control"]["folds"], strict=True):
        if a["held"] != b["held"]:
            raise ValueError("Changed folds")
    atom = np.stack([a for _, a in out])
    tail = atom[0] >= np.percentile(atom[0], 99)
    for name, a in zip(names, atom, strict=True):
        models[name]["control_tail_mean"] = float(a[tail].mean())
        models[name]["control_tail_wins"] = int((a[tail] < atom[0][tail]).sum())
    write(
        OUT / "results.json",
        {
            "models": models,
            "tail_count": int(tail.sum()),
            "hindsight_best_max": float(atom.min(0).max()),
            "checks": raw[-1].tolist(),
            "source": sha256(__file__),
            "plan": sha256(OUT / "plan.json"),
            "archive": sha256(OUT / "complete.json"),
        },
    )


if __name__ == "__main__":
    run()
