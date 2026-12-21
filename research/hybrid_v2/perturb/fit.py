"""Fit held-melt and full MgCl2 models after all frozen labels pass audit."""

import time
from itertools import product
from multiprocessing import get_context

import numpy as np
from audit_qe import audit

from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.study.storage import read, sha256, write

from ..switched import score
from ..switched.ordered import ordered_rows
from . import design, label, metrics, plan
from .plan import OUT, ROOT


def load_labels():
    freeze = read(OUT / "freeze.json")
    p = read(OUT / "plan.json", freeze["plan"])
    if (
        sha256(label.__file__) != freeze["code"]
        or p["code"] != sha256(plan.__file__)
        or p["prior"] != sha256(ROOT / "results.json")
        or freeze["qe"] != sha256(OUT / "mgcl2-qe.json")
        or p["protocol"] != sha256(plan.ROUTING / "protocol.json")
    ):
        raise ValueError("Changed study")
    rows = p["rows"]
    if [(r["fold"], *r["signs"]) for r in rows] != list(
        product(range(4), (-1, 1), (-1, 1))
    ):
        raise ValueError("Corner order")
    archive = read(OUT / "design.json")
    if (
        archive["code"] != sha256(design.__file__)
        or archive["plan"] != freeze["plan"]
        or archive["kernel"] != sha256(design.kernel.__file__)
    ):
        raise ValueError("Feature mismatch")
    values = []
    X = []
    offsets = []
    receipts = []
    for r, h in zip(rows, read(OUT / "features.json"), strict=True):
        key = r["id"]
        path = OUT / "qe" / key
        receipt = read(OUT / "done" / f"{key}.json")
        identity = read(path / "identity.json", receipt["identity"])
        if identity != {"row": r, "recipe": freeze["qe"]}:
            raise ValueError("Wrong geometry")
        result = read(path / "result.json", receipt["result"])
        if any(
            sha256(path / f) != digest for f, digest in result["files"].items()
        ) or audit(path) != read(path / "audit.json", receipt["audit"]):
            raise ValueError("Audit failed")
        values.append(np.r_[result["energy"], np.ravel(result["forces"])])
        receipts.append(receipt)
        file = OUT / "features" / f"{key}.npz"
        if sha256(file) != h:
            raise ValueError("Jacobian mismatch")
        with np.load(file) as z:
            X.append(z["X"])
            offsets.append(z["offset"])
    values = np.stack(values)
    write(
        OUT / "labels.json",
        {
            "values": values.tolist(),
            "receipts": receipts,
            "reference": metrics.metrics(values, rows),
            "plan": freeze["plan"],
        },
    )
    return rows, np.stack(X), values - np.stack(offsets), values, p["modes"]


def run_mode(mode):
    rows, U, t, values, _ = batch
    Z = design.select(U, mode)
    old = raw[0]
    X, y, P, c = score.arrays(mode, raw)
    keys, p = old[5:7]
    A, bias = ordered_rows(P, c)
    split = np.asarray(p["split"])
    groups = np.asarray(p["groups"])
    new = np.array([r["fold"] for r in rows])
    result = {}
    prior = read(ROOT / "results.json")[mode]
    for arm in ("original", "additional", "response"):
        err = np.full_like(t, np.nan)
        legacy = np.full_like(y, np.nan)
        folds = []
        for k in range(5):
            test = split == k
            held = new == k
            probes = np.isin(keys, groups[~test])
            for r in rows:
                idx = p["ids"].index(r["parent"])
                if groups[idx] != r["seed"] or split[idx] != r["fold"]:
                    raise ValueError("Parent leakage")
            if set(groups[test]) & set(groups[~test]):
                raise ValueError("Melt leakage")
            name = f"fold-{k}-{mode}.json" if k < 4 else f"model-{mode}.json"
            bundle = read(
                ROOT / name, prior["folds"][k]["model"] if k < 4 else prior["model"]
            )
            path = ROOT / name
            if arm == "original":
                w = np.r_[bundle["fit"]["weights"], bundle["extra"]]
                b = 96 * bundle["fit"]["offset"]
            else:

                def augment(a, d, mask=test, heldout=held, kind=arm):
                    if kind == "additional":
                        return np.concatenate([a[~mask], d[~heldout]])
                    return metrics.with_response(a[~mask], d[~heldout])

                w, b = contact_fit(
                    augment(X, Z),
                    augment(y, t),
                    p["spec"]["ridge"],
                    A[probes],
                    bias[probes],
                )
                bundle["fit"].update(weights=w[:702].tolist(), offset=float(b / 96))
                bundle["extra"] = w[702:].tolist()
                path = OUT / arm / name
                write(path, bundle)
            if k == 4:
                break
            err[held] = Z[held] @ w - t[held]
            err[held, 0] += b
            legacy[test] = X[test] @ w - y[test]
            legacy[test, 0] += b
            folds.append(
                {
                    "held": np.unique(groups[test]).tolist(),
                    "model": sha256(path),
                    "metrics": metrics.metrics(
                        err[held], [r for r in rows if r["fold"] == k]
                    ),
                    "unseen_order_min": float((A[~probes] @ w + bias[~probes]).min()),
                }
            )
        atom = np.linalg.norm(legacy[:, 1:].reshape(len(y), -1, 3), axis=2)
        result[arm] = {
            "folds": folds,
            "all": metrics.metrics(err, rows),
            "archive_rmse": metrics.rms(legacy[:, 1:]),
            "archive_max": float(atom.max()),
            "predicted_pair": metrics.projected(err + values, rows).tolist(),
            "model": sha256(path),
        }
        if arm == "original":
            np.testing.assert_allclose(
                result[arm]["archive_rmse"], prior["all"]["rmse"], atol=1e-9
            )
        print(mode, arm, result[arm]["all"], flush=True)
    return result


if __name__ == "__main__":
    write(
        OUT / "analysis.json",
        {
            "code": sha256(__file__),
            "metrics": sha256(metrics.__file__),
            "arms": ["original", "additional", "response"],
            "plan": sha256(OUT / "plan.json"),
        },
    )
    while (
        not (OUT / "features.json").exists()
        or len(list((OUT / "done").glob("*.json"))) < 16
    ):
        time.sleep(30)
    batch = load_labels()
    raw = score.design()
    with get_context("fork").Pool(3) as pool:
        write(
            OUT / "results.json",
            dict(zip(batch[-1], pool.map(run_mode, batch[-1]), strict=True)),
        )
