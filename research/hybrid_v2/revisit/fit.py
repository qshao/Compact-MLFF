"""Matched leave-melt-out tests of the three pair types and higher angular moments."""

from multiprocessing import get_context

import numpy as np

from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.study.storage import read, sha256, write

from ..perturb import metrics
from ..radial import design as prior
from ..radial import fit as original
from . import design
from .design import like, plan

OUT = design.OUT / "comparison"

# enabled like-ion species, higher angular moments, mixed-pair environment
MODES = {
    "control": ((), False, True),
    "cl_angular": ((1,), True, True),
    "anchored": ((0, 1), False, True),
    "cl_margin": ((1,), False, True),
    "mg": ((0,), False, True),
    "cl": ((1,), False, True),
    "both": ((0, 1), False, True),
    "angular": ((0, 1), True, True),
    "distance": ((0, 1), False, False),
    "cores": ((), False, True),
    "angular_control": ((), True, True),
}


def setup(mode, base, r, cols):
    enabled, angular, env = MODES[mode]
    active = [0, 1, 2] if mode == "cores" else sorted([1, *[2 * k for k in enabled]])
    if mode == "anchored":
        active = [1, 2]
    radial = r if env else r.reshape(*r.shape[:-1], 3, 4).sum(-1)
    codes = [radial, cols[..., active]]
    for k in enabled:
        codes.append(cols[..., 3 + 9 * k : 12 + 9 * k])
    new = np.concatenate(codes, axis=-1)
    X = np.concatenate(
        [base[..., :702], new, base[..., 711:] if angular else base[..., :0]], axis=-1
    )
    return X, 0.95 * cols[..., active].sum(-1), new.shape[-1], active


def bundle(mode, w, b, active, width):
    enabled, angular, env = MODES[mode]
    template = read(
        prior.OUT
        / "joint"
        / ("model-dense.json" if angular else "model-environment.json")
    )
    size = 12 if env else 3
    amp = np.ones(3)
    start = 702 + size
    amp[active] = 0.05 + w[start : start + len(active)]
    start += len(active)
    weights = np.zeros((2, 9))
    for k in enabled:
        weights[k] = w[start : start + 9]
        start += 9
    if start != 702 + width:
        raise ValueError("Feature order")
    template["fit"].update(
        weights=w[:702].tolist(), offset=b / 96, amplitudes=amp.tolist()
    )
    template.update(
        mode="revisit",
        radial_mode="dense" if angular else ("environment" if env else "pair"),
        radial=w[702 : 702 + size].tolist(),
        extra=w[start:].tolist(),
        like=weights.tolist(),
        like_kernel=sha256(like.__file__),
        variant=mode,
    )
    return template


def solve(X, y, P, c, width, ridge):
    # Enforce positivity on the active face if the dual solver returns a
    # slightly negative coefficient. Recheck all original inequalities.
    eye = np.eye(X.shape[-1])[702 : 702 + width]
    rows = np.vstack([P, eye])
    v, b = contact_fit(X, y, ridge, rows, np.r_[c, np.full(width, 0.25)])
    coeff = v[702 : 702 + width]
    if coeff.min() < -1e-8:
        print("Active bounds", coeff.min(), flush=True)
        keep = np.ones(len(v), bool)
        keep[702 : 702 + width] = coeff > 1e-8
        reduced = len(np.flatnonzero(keep[702 : 702 + width]))
        w, b = original.solve(X[:, :, keep], y, P[:, keep], c, reduced, ridge)
        v[:] = 0
        v[keep] = w
    coeff[coeff < 0] = 0
    if np.min(P @ v + c) < 0.25 - 1e-5:
        raise ValueError("Unverified contacts")
    return v, b


def fit(mode):
    rows, U, t, values, _ = batch
    base = "dense" if MODES[mode][1] else "short"
    X, y, P, c = original.score.arrays(base, raw)
    Z = original.previous.design.select(U, base)
    X, dx, width, active = setup(mode, X, R[0], L[0])
    P, dp, _, _ = setup(mode, P, R[1], L[1])
    Z, dz, _, _ = setup(mode, Z, R[2], L[2])
    y, t, c = y + dx, t + dz, c - dp
    A, bias = original.ordered_rows(P, c)
    margin = np.zeros_like(bias)
    if mode == "cl_margin":
        margin.reshape(-1, 9)[:, :2] = 1.0
    keys, p = raw[0][5:7]
    split, groups = np.array(p["split"]), np.array(p["groups"])
    new = np.array([r["fold"] for r in rows])
    err = np.full_like(t, np.nan)
    legacy = np.full_like(y, np.nan)
    folds = []
    for k in range(5):
        test, held = split == k, new == k
        probes = np.isin(keys, groups[~test])
        if set(groups[test]) & set(groups[~test]) or any(
            (r["seed"] in groups[test]) != bool(h)
            for r, h in zip(rows, held, strict=True)
        ):
            raise ValueError("Leakage")
        w, b = solve(
            metrics.with_response(X[~test], Z[~held]),
            metrics.with_response(y[~test], t[~held]),
            A[probes],
            (bias - margin)[probes],
            width,
            p["spec"]["ridge"],
        )
        path = OUT / (f"fold-{k}-{mode}.json" if k < 4 else f"model-{mode}.json")
        write(path, bundle(mode, w, float(b), active, width))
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
    if mode in ("control", "angular_control"):
        baseline = read(prior.OUT / "joint/results.json")[
            "dense" if mode == "angular_control" else "environment"
        ]
        np.testing.assert_allclose(
            report["predicted_pair"], baseline["predicted_pair"], atol=1e-7, rtol=0
        )
    print(mode, report["all"]["max"], report["archive_max"], flush=True)
    return report


if __name__ == "__main__":
    write(
        OUT / "plan.json",
        {
            "code": sha256(__file__),
            "design": sha256(design.OUT / "complete.json"),
            "previous": sha256(prior.OUT / "joint/results.json"),
            "labels": sha256(plan.OUT / "labels.json"),
            "modes": list(MODES),
        },
    )
    R, L = prior.load(), design.load()
    batch = original.previous.load_labels()
    raw = original.score.design()
    with get_context("fork").Pool(8) as pool:
        write(OUT / "results.json", dict(zip(MODES, pool.map(fit, MODES), strict=True)))
