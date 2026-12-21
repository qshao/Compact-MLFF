"""Post-hoc MS8 training information and prediction changes on development probes."""

import sys

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from scipy.linalg import cho_solve, cholesky

from compact_mlff.study.storage import read, sha256, write

from . import collect, plan, refit
from .evaluate import score
from .sample import BASE

OUT = BASE.parent / "ms8-information-001"
ARMS = ("ordinary", "targeted")
FAMILIES = ("automated", "previous")


def frames(name, arm, report):
    stage = "evaluation" if arm == "evaluation" else "training"
    file = f"{name}-{stage}.json"
    rows = read(BASE / file, read(BASE / "frozen" / file)["digest"])["rows"]
    receipts = report["evaluation" if stage == "evaluation" else "cost"][arm][
        "receipts"
    ]
    out = []
    for row, receipt in zip(
        (r for r in rows if r["arm"] == arm), receipts, strict=True
    ):
        path = BASE / "qe" / row["id"]
        assert read(path / "identity.json", receipt["identity"])["row"] == row
        result = read(path / "result.json", receipt["result"])
        a = plan.atoms(row)
        a.calc = SinglePointCalculator(
            a, energy=result["energy"], forces=np.array(result["forces"])
        )
        out.append(a)
    return out


def prepare(name):
    report = collect.verify(BASE, name)
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    for arm in (*ARMS, "evaluation"):
        data = frames(name, arm, report)
        if arm == "evaluation":
            assert all(a.info["role"] == "evaluation" for a in data)
            design = np.stack([refit.matrix(name, a)[:, :702] for a in data])
            values = {}
            for family in FAMILIES:
                fit = read(BASE / "fits" / name / f"{family}-baseline.json")["fit"]
                err = []
                for a in data:
                    e, f = refit.corrected(name, fit, a)
                    err.append(
                        np.r_[
                            e - a.get_potential_energy(), (f - a.get_forces()).ravel()
                        ]
                    )
                values[family] = np.stack(err)
        else:
            design, t = refit.additions(name, data)
            values = {"targets": t}
        file = folder / f"{arm}.npz"
        np.savez(file, X=design, **values)
        write(
            file.with_suffix(".json"),
            {"hash": sha256(file), "report": sha256(BASE / f"{name}-results.json")},
        )
        print(name, arm, "prepared", flush=True)


def stats(X, Y):
    """Force normal equations plus uncentred energy rows for exact pooling."""
    F = X[:, 1:].reshape(-1, X.shape[-1])
    t = Y[:, 1:].reshape(-1, Y.shape[-1])
    return F.T @ F, F.T @ t, X[:, 0], Y[:, 0]


def combine(base, extra, penalty, nforce, fixed_reg=None):
    H, B, E, T = base
    if extra is not None:
        h, b, e, t = extra
        H, B = H + h, B + b
        E, T = np.vstack((E, e)), np.vstack((T, t))
    ec = E - E.mean(0)
    H = H + (144 / nforce) * (ec.T @ ec)
    B = B + (144 / nforce) * (ec.T @ (T - T.mean(0)))
    reg = penalty * np.maximum(H.diagonal(), 1e-4)
    if fixed_reg is not None:
        reg = fixed_reg
    L = cholesky(H + np.diag(reg), lower=True)
    W = cho_solve((L, True), B)
    return H, reg, W, T.mean(0) - E.mean(0) @ W


def info(H, reg, Q):
    L = cholesky(H + np.diag(reg), lower=True)
    uncertainty = np.sum(Q.T * cho_solve((L, True), Q.T))
    return np.log(np.diag(L)).sum(), uncertainty


def query(name, X, sites):
    if name == "nacl":
        return X[1::2, 1:].reshape(-1, X.shape[-1])
    diff = (X[1::2, 1:] - X[::2, 1:]).reshape(len(sites), -1, 3, X.shape[-1])
    if np.any(sites < 0):
        raise ValueError("Missing central site")
    return diff[np.arange(len(sites)), sites].reshape(-1, X.shape[-1])


def vector(name, d, sites):
    if name == "nacl":
        return d[1::2, 1:].reshape(len(sites), -1, 3)
    change = (d[1::2, 1:] - d[::2, 1:]).reshape(len(sites), -1, 3)
    return change[np.arange(len(sites)), sites][:, None, :]


def analyze(name):
    folder = OUT / name
    report = collect.verify(BASE, name)
    digest = sha256(BASE / f"{name}-results.json")

    def cache(arm):
        meta = read(folder / f"{arm}.json")
        path = folder / f"{arm}.npz"
        if meta["report"] != digest or sha256(path) != meta["hash"]:
            raise ValueError("stale cache")
        with np.load(path) as z:
            return dict(z)

    test = cache("evaluation")
    probes = frames(name, "evaluation", report)
    sites = np.array([a.info.get("site", -1) for a in probes[::2]])
    Q = query(name, test["X"], sites)
    data, X, T, P = refit.base(name)
    models = [refit.model(name, f) for f in FAMILIES]

    def targets(t):
        return np.stack([refit.target(name, t, m) for m in models], axis=-1)

    base = stats(X, targets(T))
    out = {}
    for arm in ARMS:
        pool = frames(name, arm, report)
        groups = np.array([int(a.info["group_id"]) for a in pool])
        add = cache(arm)
        A = add["X"]
        Y = targets(add["targets"])
        extras = {"baseline": None, "full": stats(A, Y)}
        for s in np.unique(groups):
            extras[str(s)] = stats(A[groups != s], Y[groups != s])
        if arm == "targeted" and name == "nacl":
            kinds = np.array([a.info["variant"].rsplit("-", 1)[0] for a in pool])
            for kind in np.unique(kinds):
                extras["omit-" + kind] = stats(A[kinds != kind], Y[kinds != kind])
        out[arm] = {}
        for penalty in (1e-3, 1e-4):
            batches = {
                key: combine(base, x, penalty, X.shape[1] - 1)
                for key, x in extras.items()
            }
            H, reg, _, _ = batches["baseline"]
            batches["fixed_scale"] = combine(
                base, extras["full"], penalty, X.shape[1] - 1, reg
            )
            ld0, v0 = info(H, reg, Q)
            ld1, v1 = info(batches["full"][0], reg, Q)
            block = {
                "half_logdet_gain": float(ld1 - ld0),
                "query_reduction_pct": float(100 * (1 - v1 / v0)),
            }
            out[arm][str(penalty)] = block
            for i, family in enumerate(FAMILIES):
                spec = models[i]
                old = read(BASE / "fits" / name / f"{family}-baseline.json")["fit"]
                fixed = (
                    P[:, 702:][
                        :, refit.target_indices(name, spec["mode"], spec["decay"])
                    ]
                    @ np.r_[1.0, spec["amplitudes"]]
                )
                rows = {}
                for key, (_, _, weights, offset) in batches.items():
                    w = weights[:, i]
                    sep = float((P[:, :702] @ w + fixed).min())
                    if sep < 0.25 - 1e-6:
                        if key == "fixed_scale":
                            raise ValueError("Active constraint under fixed scaling")
                        mask = (
                            np.zeros(len(groups), bool)
                            if key == "baseline"
                            else groups.astype(str) != key
                        )
                        if key.startswith("omit-"):
                            mask = kinds != key[5:]
                        w, offset_i = refit.contact_fit(
                            np.concatenate([X, A[mask]]),
                            np.concatenate([targets(T)[:, :, i], Y[mask, :, i]]),
                            penalty,
                            P[:, :702],
                            fixed,
                        )
                        sep = float((P[:, :702] @ w + fixed).min())
                    else:
                        offset_i = offset[i]
                    d = test[family] + test["X"] @ (w - old["weights"])
                    d[:, 0] += offset_i - old["offset"] * len(data[0])
                    s = score(name, d, sites)
                    if penalty == spec["ridge"] and key in ("baseline", "full"):
                        recorded = report["results"][family]["models"][
                            arm if key == "full" else "baseline"
                        ]
                        for metric in ("rmse", "max", "energy_meV_atom"):
                            np.testing.assert_allclose(
                                s["all"][metric], recorded["all"][metric], atol=1e-6
                            )
                        np.testing.assert_allclose(
                            s["endpoint"], recorded["endpoint"], atol=1e-7
                        )
                    v = vector(name, d, sites)
                    if key == "baseline":
                        initial = v
                    vnorm = np.linalg.norm(v, axis=-1)
                    worst = np.unravel_index(vnorm.argmax(), vnorm.shape)
                    rows[key] = {
                        "paired_norms": vnorm.max(axis=1).tolist(),
                        "stress_kinds": [a.info["variant"] for a in probes[1::2]],
                        "routine_p95": s["ordinary"]["p95"],
                        "overall_rmse": s["all"]["rmse"],
                        "endpoint": s["endpoint"],
                        "routine": s["ordinary"]["rmse"],
                        "min_contact": sep,
                        "worst": probes[2 * worst[0] + 1].info["config_id"],
                        "atom": int(worst[1] if name == "nacl" else sites[worst[0]]),
                        "change_rms": float(
                            np.sqrt(np.mean(np.sum((v - initial) ** 2, axis=-1)))
                        ),
                        "batch_rmse": float(
                            np.mean((A[:, 1:] @ w - Y[:, 1:, i]) ** 2) ** 0.5
                        ),
                    }
                block[family] = rows
            print(name, arm, penalty, ld1 - ld0, 100 * (1 - v1 / v0), flush=True)
    write(folder / "diagnostics.json", {"source": digest, "results": out})


if __name__ == "__main__":
    {"prepare": prepare, "analyze": analyze}[sys.argv[1]](sys.argv[2])
