"""Whole-melt energy and force difference diagnostics on the 128 DFT pairs."""

import numpy as np

from compact_mlff.evaluation.landscape import displacements
from compact_mlff.study.storage import read, sha256, write

from .ordered import ROOT
from .score import MODES, OUT, arrays, design


def changes(v):
    return v[1::2] - v[::2]


def summary(v):
    return {
        "rmse": float(np.sqrt(np.mean(v**2))),
        "p95": float(np.percentile(abs(v), 95)),
        "max": float(abs(v).max()),
    }


def metrics(v, sites):
    delta = changes(v)
    force = delta[:, 1:].reshape(len(sites), -1, 3)
    norm = np.linalg.norm(force, axis=2)
    return {
        "energy_meV_cell": summary(1000 * delta[:, 0]),
        "atomic_force": summary(norm),
        "central_force": summary(norm[np.arange(len(sites)), sites]),
    }


def run():
    raw = design()
    data = raw[0][0]
    protocol = raw[0][6]
    sites = np.array([a.info["site"] for a in data[::2]])
    dx = displacements(data)
    if np.max(abs(dx[np.arange(len(dx)), sites])) > 1e-6:
        raise ValueError("Center moved")
    ref = np.stack(
        [np.r_[a.get_potential_energy(), a.get_forces().ravel()] for a in data]
    )
    report = {
        "reference_changes": metrics(ref, sites),
        "largest_displacement_A": float(np.linalg.norm(dx, axis=2).max()),
        "source": sha256(__file__),
    }
    for folder, key in [(OUT, "guard"), (ROOT, "ordered")]:
        models = read(folder / "results.json")
        if folder == OUT:
            models = models["models"]
        scores = {}
        for mode in MODES:
            X, y, *_ = arrays(mode, raw)
            v = np.full_like(y, np.nan)
            for k, fold in enumerate(models[mode]["folds"]):
                test = np.array(protocol["split"]) == k
                if (
                    fold["held"]
                    != np.unique(np.array(protocol["groups"])[test]).tolist()
                ):
                    raise ValueError("Wrong fold")
                bundle = read(folder / f"fold-{k}-{mode}.json", fold["model"])
                w = np.r_[bundle["fit"]["weights"], bundle["extra"]]
                v[test] = X[test] @ w - y[test]
                v[test, 0] += len(data[0]) * bundle["fit"]["offset"]
            summary_error = metrics(v, sites)
            np.testing.assert_allclose(
                summary_error["central_force"]["rmse"],
                models[mode]["all"]["response"],
                atol=1e-9,
            )
            scores[mode] = {
                "errors": summary_error,
                "predicted_changes": metrics(ref + v, sites),
            }
        report[key] = scores
    write(OUT / "response.json", report)


if __name__ == "__main__":
    run()
