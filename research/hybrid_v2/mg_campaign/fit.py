"""Frozen four-by-four development comparison. Evaluation labels are inaccessible here."""

from itertools import product
from multiprocessing import get_context

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..perturb import metrics
from . import design, diagnose, observables
from .design import MODES, prior
from .plan import OUT, PRIOR

ARMS = {
    "none": (),
    "ordinary": ("ordinary",),
    "targeted": ("targeted",),
    "combined": ("ordinary", "targeted"),
}
REFERENCE = "cl_margin-none"
FOLDER = OUT / "fits"


def candidates():
    return [f"{m}-{a}" for m, a in product(MODES, ARMS)]


def model_path(key, k=4):
    return FOLDER / key / f"{k}.json"


def choice(results):
    base = results[REFERENCE]
    eligible = []
    for key, r in results.items():
        if (
            all(r[k]["passed"] for k in ("archive", "corners", "ordinary", "targeted"))
            and r["archive"]["force_rmse"] <= base["archive"]["force_rmse"] * 1.05
            and not sum(f["misses"] for f in r["folds"])
            and all(
                s["min_compressed"] > 0 and s["reversals"] == 0
                for s in r["grid"].values()
            )
            and r["targeted"]["max"] < base["targeted"]["max"]
        ):
            eligible.append(key)
    eligible.sort(key=lambda k: (results[k]["targeted"]["max"], k))
    return eligible, eligible[0] if eligible else REFERENCE


def train_one(key):
    mode, arm = key.split("-")
    previous = read(PRIOR / "results.json")[mode]
    original = prior.original
    rows, U, t, values, _ = corners
    base = "dense" if prior.MODES[mode][1] else "short"
    X, y, P, c = original.score.arrays(base, raw)
    Z = original.previous.design.select(U, base)
    X, dx, width, active = prior.setup(mode, X, R[0], L[0])
    P, dp, _, _ = prior.setup(mode, P, R[1], L[1])
    Z, dz, _, _ = prior.setup(mode, Z, R[2], L[2])
    y, t, c = y + dx, t + dz, c - dp
    A, bias = original.ordered_rows(P, c)
    margin = np.zeros_like(bias)
    if mode == "cl_margin":
        margin.reshape(-1, 9)[:, :2] = 1.0
    keys, p = raw[0][5:7]
    split, groups = np.asarray(p["split"]), np.asarray(p["groups"])
    W, offset = design.project(features, mode)
    target = reference - offset
    use = np.array([r["kind"] in ARMS[arm] for r in additions])
    blocks = [
        (X, y, split),
        (Z, t, np.array([r["fold"] for r in rows])),
        (W, target, np.array([r["fold"] for r in additions])),
    ]
    errors = [np.full_like(v, np.nan) for _, v, _ in blocks]
    folds = []
    models = []
    for k in range(5):
        test, held, new = [s == k for _, _, s in blocks]
        selected = use & ~new
        probes = np.isin(keys, groups[~test])
        if set(groups[test]) & set(groups[~test]) or any(
            (r["seed"] in groups[test]) != bool(h) or r["seed"] not in groups
            for batch, mask in ((rows, held), (additions, new))
            for r, h in zip(batch, mask, strict=True)
        ):
            raise ValueError("Melt leakage")
        path = model_path(key, k)
        if not path.exists():
            if arm == "none":
                h = previous["model"] if k == 4 else previous["folds"][k]["model"]
                bundle = read(
                    PRIOR
                    / (f"model-{mode}.json" if k == 4 else f"fold-{k}-{mode}.json"),
                    h,
                )
            else:
                w, b = prior.solve(
                    metrics.with_response(
                        np.concatenate([X[~test], W[selected]]), Z[~held]
                    ),
                    metrics.with_response(
                        np.concatenate([y[~test], target[selected]]), t[~held]
                    ),
                    A[probes],
                    (bias - margin)[probes],
                    width,
                    p["spec"]["ridge"],
                )
                bundle = prior.bundle(mode, w, float(b), active, width)
            write(path, bundle)
        model = read(path)
        models.append(model)
        w, b = design.vector(model)
        if (A[probes] @ w + (bias - margin)[probes]).min() < 0.25 - 1e-5 or w[
            702 : 702 + width
        ].min() < -1e-12:
            raise ValueError("Infeasible fit")
        if k == 4:
            break
        for (M, v, s), err in zip(blocks, errors, strict=True):
            err[s == k] = M[s == k] @ w - v[s == k]
            err[s == k, 0] += b
        order = A[~probes] @ w + bias[~probes]
        folds.append(
            {
                "held": np.unique(groups[test]).tolist(),
                "added": [
                    r["id"] for r, yes in zip(additions, selected, strict=True) if yes
                ],
                "model": sha256(path),
                "misses": int((order < 0.25 - 1e-5).sum()),
                "min": float(order.min()),
            }
        )
    archive, probe, fresh = errors
    if arm == "none":
        np.testing.assert_allclose(
            metrics.projected(probe + values, rows),
            previous["predicted_pair"],
            atol=1e-7,
            rtol=0,
        )
        np.testing.assert_allclose(
            metrics.rms(archive[:, 1:]), previous["archive_rmse"], atol=1e-9, rtol=0
        )
    report = {
        "model": sha256(path),
        "folds": folds,
        "archive": observables.summary(archive),
        "corners": observables.summary(probe),
        "grid": diagnose.score(grid, models),
        **observables.paired(fresh, additions),
    }
    write(
        path.parent / "oof.json",
        {"predictions": (fresh + reference).tolist(), "model": report["model"]},
    )
    write(path.parent / "results.json", report)
    print(key, report["targeted"]["max"], report["archive"]["force_rmse"], flush=True)
    return report


def run():
    global R, L, corners, raw, reference, additions, features, grid
    additions, reference = observables.labels("training")
    if read(OUT / "geometry.json") != {
        "code": sha256(design.__file__),
        "training": sha256(OUT / "training.json"),
        "original": sha256(design.old.__file__),
    }:
        raise ValueError("Changed features")
    R, L = prior.prior.load(), prior.design.load()
    corners = prior.original.previous.load_labels()
    raw = prior.original.score.design()
    features = design.load()
    grid = diagnose.load()
    write(
        FOLDER / "plan.json",
        {
            "code": sha256(__file__),
            "prior": sha256(prior.__file__),
            "metrics": sha256(observables.__file__),
            "labels": sha256(OUT / "training/labels.json"),
            "grid": sha256(OUT / "grid.json"),
            "features": sha256(OUT / "features.json"),
            "arms": ARMS,
            "modes": MODES,
        },
    )
    keys = candidates()
    with get_context("fork").Pool(6) as pool:
        results = dict(zip(keys, pool.map(train_one, keys), strict=True))
    eligible, primary = choice(results)
    write(FOLDER / "results.json", results)
    write(
        OUT / "freeze.json",
        {
            "models": {k: v["model"] for k, v in results.items()},
            "results": sha256(FOLDER / "results.json"),
            "plan": sha256(FOLDER / "plan.json"),
            "training": sha256(OUT / "training.json"),
            "primary": primary,
            "eligible": eligible,
            "reference": REFERENCE,
            "diagnostic": not eligible,
            "limits": observables.LIMITS,
        },
    )
    print("Selected", primary, "eligible", eligible, flush=True)


if __name__ == "__main__":
    run()
