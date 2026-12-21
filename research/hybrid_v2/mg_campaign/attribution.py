"""Training-only decomposition of separating force changes, with reconstruction checks."""

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..perturb.metrics import projected, rms
from . import design, fit
from .plan import OUT


def partition(mode):
    enabled, angular, _ = design.prior.MODES[mode]
    count = 1 + len(enabled)
    terms = {
        "two_body": slice(0, 42),
        "shells": slice(42, 372),
        "shifted_shells": slice(372, 702),
        "mg_cl_spline": slice(702, 714),
        "core_adjustment": slice(714, 714 + count),
    }
    start = 714 + count
    for j in enabled:
        terms[("mg_mg_spline", "cl_cl_spline")[j]] = slice(start, start + 9)
        start += 9
    if angular:
        terms["higher_moments"] = slice(start, start + 32)
    return terms


def decompose(key, rows, values, features, report):
    mode = key.split("-")[0]
    W, offset = design.project(features, mode)
    terms = partition(mode)
    projected_columns = 0.5 * np.stack(
        [
            (
                a[1:].reshape(96, 3, -1)[r["pair"][1]]
                - a[1:].reshape(96, 3, -1)[r["pair"][0]]
            ).T
            @ r["radial"]
            for a, r in zip(W, rows, strict=True)
        ]
    )
    components = {"fixed": projected(offset, rows)}
    knots = []
    for k, record in enumerate(report["folds"]):
        held = np.array([r["seed"] in record["held"] for r in rows])
        model = read(fit.model_path(key, k), record["model"])
        w, _ = design.vector(model)
        for label, cols in terms.items():
            v = components.setdefault(label, np.full(len(rows), np.nan))
            v[held] = projected_columns[held, cols] @ w[cols]
        knots.append(
            {
                "fold": k,
                "mg_mg": model["like"][0],
                "mg_amplitude": model["fit"]["amplitudes"][0],
            }
        )
    pred = projected(
        np.array(read(fit.model_path(key).parent / "oof.json")["predictions"]), rows
    )
    np.testing.assert_allclose(sum(components.values()), pred, rtol=0, atol=1e-7)
    target = projected(values, rows)
    features_by_pair = {}
    for label, v in components.items():
        dv = v[1::2] - v[::2]
        features_by_pair[label] = {"changes": dv.tolist(), "rms": rms(dv)}
    delta = (pred - target)[1::2] - (pred - target)[::2]
    np.testing.assert_allclose(
        rms(delta), report["pair_change_rmse"], atol=1e-9, rtol=0
    )
    return {
        "components": features_by_pair,
        "coefficients": knots,
        "response_error": delta.tolist(),
        "error_by_radius": {
            str(r): rms(delta[np.array([a["after"] == r for a in rows[::2]])])
            for r in (2.4, 2.6)
        },
    }


def run():
    freeze = read(OUT / "freeze.json")
    reports = read(OUT / "fits/results.json", freeze["results"])
    labels = read(
        OUT / "training/labels.json",
        read(OUT / "fits/plan.json", freeze["plan"])["labels"],
    )
    rows = read(OUT / "training.json", labels["manifest"])["rows"]
    values = np.asarray(labels["values"])
    features = design.load()
    results = {k: decompose(k, rows, values, features, r) for k, r in reports.items()}
    write(
        OUT / "attribution.json",
        {
            "code": sha256(__file__),
            "source": freeze["results"],
            "ids": [r["id"] for r in rows[::2]],
            "reference": projected(values, rows).tolist(),
            "results": results,
        },
    )
    for k in (
        "cl_margin-none",
        "cl_margin-targeted",
        "both-none",
        "both-targeted",
        "cl_angular-combined",
    ):
        r = results[k]
        print(
            k,
            r["error_by_radius"],
            {n: round(v["rms"], 4) for n, v in r["components"].items()},
        )


if __name__ == "__main__":
    run()
