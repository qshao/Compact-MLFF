"""QE receipts, paired observables and common static limits."""

import numpy as np
from audit_qe import audit

from compact_mlff.study.storage import read, sha256, write

from ..perturb.metrics import projected, rms
from . import label, plan
from .plan import OUT

LIMITS = {"force_rmse": 0.10, "p95": 0.35, "max": 0.8, "energy_meV_atom": 5.0}


def labels(stage):
    if stage not in ("training", "evaluation"):
        raise ValueError(stage)
    root = OUT / stage
    f = root / "mgcl2-qe.json"
    path = OUT / f"{stage}.json"
    if read(root / "identity.json") != {
        "code": sha256(label.__file__),
        "input": sha256(path),
        "qe": sha256(f),
    }:
        raise ValueError("Changed stage")
    dataset = read(path)
    if stage == "training":
        if (
            dataset["source"] != sha256(plan.__file__)
            or dataset["prior"] != sha256(plan.PRIOR / "results.json")
            or dataset["analysis"]
            != sha256(plan.__file__.replace("plan.py", "PROTOCOL.md"))
        ):
            raise ValueError("Changed protocol")
    elif dataset["freeze"] != sha256(OUT / "freeze.json") or sha256(f) != sha256(
        OUT / "training/mgcl2-qe.json"
    ):
        raise ValueError("Changed evaluation")
    rows = dataset["rows"]
    if len(rows) != (16 if stage == "training" else 24) or len(
        {r["id"] for r in rows}
    ) != len(rows):
        raise ValueError("Incomplete batch")
    values = []
    receipts = []
    for r in rows:
        key = r["id"]
        p = root / "qe" / key
        receipt = read(root / "done" / f"{key}.json")
        if read(p / "identity.json", receipt["identity"]) != {
            "row": r,
            "recipe": sha256(f),
        }:
            raise ValueError("Geometry mismatch")
        result = read(p / "result.json", receipt["result"])
        if any(sha256(p / k) != h for k, h in result["files"].items()) or audit(
            p
        ) != read(p / "audit.json", receipt["audit"]):
            raise ValueError("Invalid label")
        values.append(np.r_[result["energy"], np.ravel(result["forces"])])
        receipts.append(receipt)
    v = np.stack(values)
    if v.shape != (len(rows), 289) or not np.isfinite(v).all():
        raise ValueError("Invalid QE series")
    write(
        root / "labels.json",
        {"manifest": sha256(path), "receipts": receipts, "values": v.tolist()},
    )
    return rows, v


def summary(error):
    if (
        error.ndim != 2
        or error.shape[1] != 289
        or not len(error)
        or not np.isfinite(error).all()
    ):
        raise ValueError("Invalid errors")
    atom = np.linalg.norm(error[:, 1:].reshape(len(error), 96, 3), axis=-1)
    metrics = {
        "count": len(error),
        "energy_meV_atom": 1000 * rms(error[:, 0]) / 96,
        "force_rmse": rms(error[:, 1:]),
        "max": float(atom.max()),
        "worst": list(map(int, np.unravel_index(atom.argmax(), atom.shape))),
        **{f"p{p}": float(np.percentile(atom, p)) for p in (75, 95, 99)},
    }
    metrics["passed"] = all(metrics[k] <= v for k, v in LIMITS.items())
    return metrics


def paired(error, rows):
    if len(error) != len(rows) or not rows or len(rows) % 2:
        raise ValueError("Incomplete pairs")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if (a["kind"], b["kind"]) != ("ordinary", "targeted") or any(
            a[k] != b[k] for k in ("pair", "radial", "seed", "step", "before", "after")
        ):
            raise ValueError("Broken pairs")
    pair = projected(error, rows)
    delta = pair[1::2] - pair[::2]
    result = {
        "pair_change_rmse": rms(delta),
        "pair_change_max": float(abs(delta).max()),
        "energy_change_meV_cell": 1000 * rms(error[1::2, 0] - error[::2, 0]),
        "signed_change_errors": delta.tolist(),
    }
    for n, key in enumerate(("ordinary", "targeted")):
        result[key] = {
            **summary(error[n::2]),
            "pair_rmse": rms(pair[n::2]),
            "signed_errors": pair[n::2].tolist(),
        }
    return result
