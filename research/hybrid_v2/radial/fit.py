"""Whole-melt constrained fits. Preserve the previous response loss and contact constraints."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.study.storage import read, sha256, write

from ..perturb import fit as previous
from ..perturb import metrics
from ..switched import score
from ..switched.ordered import ordered_rows
from .design import OUT, load, plan, radial


def replace(old, new, mode):
    if mode == "pair":
        new = new.reshape(*new.shape[:-1], 3, 4).sum(-1)
    return np.concatenate(
        [old[..., :702], new, old[..., 711:] if mode == "dense" else old[..., :0]],
        axis=-1,
    )


def solve(X, y, P, c, width, ridge):
    # contact_fit uses a common 0.25 lower bound. Cancel that constant for
    # radial coefficient constraints, then remove only roundoff negatives.
    bounds = np.eye(X.shape[-1])[702 : 702 + width]
    w, b = contact_fit(
        X, y, ridge, np.vstack([P, bounds]), np.r_[c, np.full(width, 0.25)]
    )
    v = w[702 : 702 + width]
    if np.min(v) < -1e-8:
        raise ValueError("Negative coefficient")
    v[v < 0] = 0
    if np.min(P @ w + c) < 0.25 - 1e-5:
        raise ValueError("Contact failure")
    return w, b


def fit(mode, context=None, kind=None):
    if context is None:
        raw, batch, R, exp = baseline
    else:
        raw, batch, R, exp = context
    folder = OUT / kind if kind else OUT
    rows, U, t, values, _ = batch
    old = raw[0]
    base = "dense" if mode == "dense" else "short"
    X, y, P, c = score.arrays(base, raw)
    X = replace(X, R[0], mode)
    P = replace(P, R[1], mode)
    Z = replace(previous.design.select(U, base), R[2], mode)
    if kind:
        # Put the remaining exponential coefficient immediately after the
        # radial weights so it shares their positivity constraint.
        end = 702 + radial.WIDTH[mode]

        def extend(v, col):
            if kind == "trim":
                # Remove the first Mg-Cl Gaussian at 1.7 A.
                v[..., 14] = 0
            return np.concatenate([v[..., :end], col[..., None], v[..., end:]], -1)

        X, P, Z = [extend(v, col) for v, col in zip((X, P, Z), exp, strict=True)]
        y = y + 0.95 * exp[0]
        c = c - 0.95 * exp[1]
        t = t + 0.95 * exp[2]
    keys, p = old[5:7]
    A, bias = ordered_rows(P, c)
    split = np.array(p["split"])
    groups = np.array(p["groups"])
    new = np.array([r["fold"] for r in rows])
    err = np.full_like(t, np.nan)
    legacy = np.full_like(y, np.nan)
    folds = []
    width = radial.WIDTH[mode]
    for k in range(5):
        test, held = split == k, new == k
        probes = np.isin(keys, groups[~test])
        if set(groups[test]) & set(groups[~test]) or any(
            (r["seed"] in groups[test]) != bool(h)
            for r, h in zip(rows, held, strict=True)
        ):
            raise ValueError("Melt leakage")
        w, b = solve(
            metrics.with_response(X[~test], Z[~held]),
            metrics.with_response(y[~test], t[~held]),
            A[probes],
            bias[probes],
            width + int(bool(kind)),
            p["spec"]["ridge"],
        )
        path = folder / (f"fold-{k}-{mode}.json" if k < 4 else f"model-{mode}.json")
        template = read(plan.OUT / "response" / f"model-{base}.json")
        template["fit"].update(weights=w[:702].tolist(), offset=float(b / 96))
        if kind:
            template["fit"]["amplitudes"][1] = float(0.05 + w[702 + width])
        template["extra"] = w[702 + width + int(bool(kind)) :].tolist()
        template.update(
            radial_mode=mode,
            radial=w[702 : 702 + width].tolist(),
            radial_kernel=sha256(radial.__file__),
        )
        template["mode"] = "radial"
        write(path, template)
        if k == 4:
            break
        err[held] = Z[held] @ w - t[held]
        err[held, 0] += b
        legacy[test] = X[test] @ w - y[test]
        legacy[test, 0] += b
        order = A[~probes] @ w + bias[~probes]
        folds.append(
            {
                "held": np.unique(groups[test]).tolist(),
                "model": sha256(path),
                "metrics": metrics.metrics(
                    err[held], [r for r in rows if r["fold"] == k]
                ),
                "contact_min": float((P[~probes] @ w + c[~probes]).min()),
                "order_min": float(order.min()),
                "misses": int((order < 0.25 - 1e-5).sum()),
            }
        )
    atom = np.linalg.norm(legacy[:, 1:].reshape(len(y), -1, 3), axis=2)
    report = {
        "folds": folds,
        "all": metrics.metrics(err, rows),
        "archive_rmse": metrics.rms(legacy[:, 1:]),
        "archive_max": float(atom.max()),
        "archive_p95": float(np.percentile(atom, 95)),
        "archive_energy_meV_atom": 1000 * metrics.rms(legacy[:, 0]) / 96,
        "predicted_pair": metrics.projected(err + values, rows).tolist(),
        "model": sha256(path),
    }
    print(mode, report["all"], template["radial"], flush=True)
    return report


if __name__ == "__main__":
    OUT = OUT / "control"
    write(
        OUT / "plan.json",
        {
            "source": sha256(__file__),
            "design": sha256(OUT.parent / "design.json"),
            "features": sha256(OUT.parent / "complete.json"),
            "prior": sha256(plan.OUT / "results.json"),
            "labels": sha256(plan.OUT / "labels.json"),
            "modes": list(radial.WIDTH),
        },
    )
    R = load()
    batch = previous.load_labels()
    raw = score.design()
    baseline = (raw, batch, R, None)
    with get_context("fork").Pool(3) as pool:
        write(
            OUT / "results.json",
            dict(zip(radial.WIDTH, pool.map(fit, radial.WIDTH), strict=True)),
        )
