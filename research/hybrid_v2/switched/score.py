"""Whole-melt comparison with held-out contact replay bundles."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import check_limits
from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.study.storage import read, sha256, write

from ..experts import score as prior
from ..landscape.assemble import POINT
from . import cache
from .cache import OUT, ionic_response, kernel

MODES = ("guarded", "short", "adaptive", "dense")


def design():
    plan = read(OUT / "plan.json")
    for key, path in [
        ("cache", cache.__file__),
        ("kernel", kernel.__file__),
        ("prior", prior.OUT / "results.json"),
        ("solver", ionic_response.__file__),
        ("protocol", cache.ROUTING / "protocol.json"),
    ]:
        if sha256(path) != plan[key]:
            raise ValueError(key)
    old = prior.design()
    rows = []
    stats = []
    for k, h in enumerate(read(OUT / "complete.json")):
        path = OUT / f"part-{k}.npz"
        if sha256(path) != h:
            raise ValueError("Changed row")
        with np.load(path) as a:
            rows.extend(a["v"])
            stats.extend(a["checks"])
    n = len(old[0])
    return old, np.stack(rows[:n]), np.stack(rows[n:])[:, 0], np.mean(stats[:n], 0)


def arrays(mode, raw):
    old, v, t, _ = raw
    _, X, y, P, c, _, _, base, probes, _ = old

    def extra(a, b):
        if mode == "guarded":
            return b[..., 4:13]
        if mode == "short":
            return a[..., 1:10]
        if mode == "dense":
            return np.concatenate([a[..., 1:10], b[..., 13:]], -1)
        if mode == "adaptive":
            return a[..., 1:]
        raise ValueError(mode)

    return (
        np.concatenate([X, extra(v, base)], 2),
        y - base[:, :, 0] - v[:, :, 0],
        np.c_[P, extra(t, probes)],
        c + probes[:, 0] + t[:, 0],
    )


def fit(mode):
    data, _, _, _, _, keys, p, *_ = raw[0]
    X, y, P, c = arrays(mode, raw)
    block = np.array(p["split"])
    groups = np.array(p["groups"])
    dx = displacements(data)
    sites = np.array([a.info["site"] for a in data[::2]])
    errors = np.full_like(y, np.nan)
    folds = []
    for k in range(5):
        test = block == k
        probes = np.isin(keys, groups[~test])
        if set(groups[test]) & set(groups[~test]):
            raise ValueError("Leakage")
        w, b = contact_fit(X[~test], y[~test], p["spec"]["ridge"], P[probes], c[probes])
        margin = P @ w + c
        path = OUT / (f"fold-{k}-{mode}.json" if k < 4 else f"model-{mode}.json")
        write(
            path,
            {
                "mode": mode,
                "kernel": sha256(kernel.__file__),
                "stationary": sha256(prior.ex.__file__),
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
        if k == 4:
            break
        d = X[test] @ w - y[test]
        d[:, 0] += b
        errors[test] = d
        folds.append(
            {
                "held": np.unique(groups[test]).tolist(),
                "rmse": float(np.mean(d[:, 1:] ** 2) ** 0.5),
                "train_min": float(margin[probes].min()),
                "unseen_min": float(margin[~probes].min()),
                "failures": int((margin[~probes] < 0.25 - 1e-5).sum()),
                "model": sha256(path),
            }
        )
    f = errors[:, 1:].reshape(len(data), -1, 3)
    m = landscape(f, dx, sites)
    m.pop("stiffness_errors")
    m["energy_meV_atom"] = (
        1000 * float(np.mean(errors[:, 0] ** 2) ** 0.5) / len(data[0])
    )
    i, j = np.unravel_index(np.linalg.norm(f, axis=-1).argmax(), f.shape[:2])
    print(mode, m, flush=True)
    return {
        "all": m,
        "gates": check_limits(m, POINT),
        "folds": folds,
        "worst": [p["ids"][i], int(j)],
        "model": sha256(path),
        "all_fit_min": float(margin.min()),
    }


if __name__ == "__main__":
    raw = design()
    with get_context("fork").Pool(4) as pool:
        models = dict(zip(MODES, pool.map(fit, MODES), strict=True))
    write(
        OUT / "results.json",
        {
            "models": models,
            "activity": raw[-1].tolist(),
            "source": sha256(__file__),
            "plan": sha256(OUT / "plan.json"),
            "archive": sha256(OUT / "complete.json"),
        },
    )
