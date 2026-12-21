"""Train the switch and local weights jointly using training-fold regression only."""

import time

import numpy as np
import torch
from scipy.linalg import cholesky, lstsq, solve_triangular
from scipy.optimize import minimize_scalar, nnls

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import check_limits
from compact_mlff.physics import benefit
from compact_mlff.physics.projection import ridge_map
from compact_mlff.study.storage import read, sha256, write

from ..landscape.assemble import POINT
from .features import BUDGETS, train
from .prepare import CACHE, OUT, fetch


def profile(X, y, P, c, delta, contact, penalty):
    """Exact bounded amplitude optimum for each width along its ridge solution path."""
    target = np.concatenate([y[..., None], -delta], axis=2)
    W, B = ridge_map(X, target, penalty)
    residual = X @ W - target
    residual[:, 0] += B
    residual[:, 0] *= np.sqrt(144 / (X.shape[1] - 1))
    F = X[:, 1:].reshape(-1, X.shape[-1])
    E = X[:, 0] - X[:, 0].mean(0)
    H = F.T @ F + 144 / (X.shape[1] - 1) * (E.T @ E)
    diag = np.maximum(H.diagonal(), 1e-4)
    H.flat[:: len(H) + 1] += penalty * diag
    A = residual.reshape(-1, len(B))
    h = A.T @ A + penalty * W.T @ (diag[:, None] * W)
    L = cholesky(H, lower=True)
    D = solve_triangular(L, P.T, lower=True)
    scale = np.maximum(np.linalg.norm(D, axis=0), 1e-15)
    _, R = np.linalg.qr(D / scale, mode="reduced")
    intercept = P @ W[:, 0] + c
    slope = P @ W[:, 1:] + contact
    rhs = np.column_stack([0.25 - intercept, -slope]) / scale[:, None]
    z = lstsq(R.T, rhs, lapack_driver="gelsy")[0]
    if np.max(abs(R.T @ z - rhs)) > 1e-7:
        raise ValueError("Dependent contact equations")
    rows = []
    for i in range(1, len(B)):

        def solve(a, i=i):
            dual, _ = nnls(R, z[:, 0] + a * z[:, i], maxiter=20 * len(P))
            shift = R @ dual
            return float(
                h[0, 0] + 2 * a * h[0, i] + a * a * h[i, i] + shift @ shift
            ), dual

        def objective(a, solve=solve):
            return solve(a)[0]

        best = minimize_scalar(
            objective, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-7}
        )
        if not best.success:
            raise ValueError("Amplitude search failed")
        amp = min((0.0, 1.0, float(best.x)), key=objective)
        loss, dual = solve(amp)
        W[:, i] = W[:, 0] + amp * W[:, i] + solve_triangular(L.T, D @ (dual / scale))
        B[i] = np.mean(y[:, 0] - amp * delta[:, 0, i - 1] - X[:, 0] @ W[:, i])
        sep = float((P @ W[:, i] + c + amp * contact[:, i - 1]).min())
        if not np.isfinite(loss + sep) or sep < 0.25 - 1e-5:
            raise ValueError("Contact constraint failed")
        rows.append({"amplitude": amp, "objective": loss, "min_contact": sep})
    return W, B, rows


def run():
    while not (OUT / "response-4.json").exists():
        time.sleep(10)
    protocol = read(OUT / "protocol.json", read(OUT / "ready.json")["protocol"])
    spec = protocol["spec"]
    data = train("mgcl2")
    dx = displacements(data)
    sites = np.array([a.info["site"] for a in data[::2]], int)
    split = np.array(protocol["split"])
    groups = np.array(protocol["groups"])
    with fetch("design") as raw:
        X, y, P, c, keys = (raw[k] for k in ("X", "y", "P", "c", "keys"))
    errors = {b: np.full_like(y, np.nan) for b in BUDGETS}
    records = {b: [] for b in BUDGETS}
    selected = {b: np.zeros((len(y), 96), bool) for b in BUDGETS}
    improvement = np.full((len(y), 96), np.nan)
    with fetch("features") as raw:
        x, z = raw["x"], raw["z"]

    def measure(d, mask):
        m = landscape(
            d[mask, 1:].reshape(mask.sum(), 96, 3), dx[mask[::2]], sites[mask[::2]]
        )
        m.pop("stiffness_errors")
        m["energy_meV_atom"] = float(1000 * np.mean(d[mask, 0] ** 2) ** 0.5 / 96)
        return m

    for outer in range(5):
        reg = read(
            OUT / f"reg-{outer}.json", read(OUT / "branches.json")["models"][outer]
        )
        test = split == outer
        if reg["training"] != np.flatnonzero(~test).tolist() or set(groups[test]) & set(
            groups[~test]
        ):
            raise ValueError("Invalid outer split")
        probes = np.isin(keys, groups[~test])
        with fetch(f"response-{outer}") as arr:
            v = arr["values"]
            active = arr["active"][: len(data)]
        delta = v[: len(data)]
        contact = v[len(data) :, 0]
        W, B, rows = profile(
            X[~test],
            y[~test],
            P[probes],
            c[probes],
            delta[~test],
            contact[probes],
            spec["ridge"],
        )
        score = benefit.predict_gain(
            torch.from_numpy(x), torch.from_numpy(z), reg["reg"]
        ).numpy()
        if outer < 4:
            with fetch(f"omit{outer}") as archive:
                if not np.array_equal(archive["indices"], np.flatnonzero(test)):
                    raise ValueError("Wrong reference split")
                e = archive["errors"][:, 1:].reshape(-1, 96, 3, 2)
                improvement[test] = (e[:, :, :, 0] ** 2 - e[:, :, :, 1] ** 2).sum(2)
        for j, b in enumerate(BUDGETS):
            k = min((2 * j, 2 * j + 1), key=lambda i: rows[i]["objective"])
            a = rows[k]["amplitude"]
            w = W[:, k + 1]
            bias = B[k + 1]
            route = {
                "threshold": reg["thresholds"][str(b)],
                "width": reg["widths"][k % 2],
                "amplitude": a,
                "budget": b,
            }
            mask = score > route["threshold"]
            np.testing.assert_array_equal(active[:, k], mask.sum(1))
            if outer == 4:
                write(
                    OUT / f"model-{b}.json",
                    {
                        "route": route,
                        "reg": reg["reg"],
                        "kernel": reg["kernel"],
                        "fit": {
                            **spec,
                            "mode": "formal",
                            "weights": w.tolist(),
                            "offset": float(bias / 96),
                        },
                        "choices": rows[2 * j : 2 * j + 2],
                        "source": sha256(__file__),
                    },
                )
                continue
            d = errors[b]
            d[test] = X[test] @ w - y[test] + a * delta[test, :, k]
            d[test, 0] += bias
            selected[b][test] = mask[test] & (a > 0)
            records[b].append(
                {
                    "held": np.unique(groups[test]).tolist(),
                    "route": route,
                    "choices": rows[2 * j : 2 * j + 2],
                    "active": float(mask[test].mean()),
                    "metrics": measure(d, test),
                }
            )
        print("Fitted", outer, flush=True)
    result = {}
    for b, d in errors.items():
        mask = selected[b]
        m = measure(d, np.ones(len(d), bool))
        norm = np.linalg.norm(d[:, 1:].reshape(len(d), 96, 3), axis=-1)
        i, j = np.unravel_index(norm.argmax(), norm.shape)
        result[str(b)] = {
            "all": m,
            "gates": check_limits(m, POINT),
            "folds": records[b],
            "active": float(mask.mean()),
            "range": [int(mask.sum(1).min()), int(mask.sum(1).max())],
            "worst": [protocol["ids"][i], int(j)],
            "selected_gain": float(improvement[mask].mean()),
            "other_gain": float(improvement[~mask].mean()),
            "positive_fraction": float((improvement[mask] > 0).mean()),
            "idealized_rmse": float(
                (
                    read(CACHE / "results.json")["models"]["light"]["all"]["rmse"] ** 2
                    - (improvement * mask).mean() / 3
                )
                ** 0.5
            ),
            "model": sha256(OUT / f"model-{b}.json"),
        }
        print(b, m, flush=True)
    write(OUT / "results.json", result)


if __name__ == "__main__":
    run()
