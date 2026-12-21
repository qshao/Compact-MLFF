"""Post hoc difficulty checks on fixed-time versus diversity-selected frames."""

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .curve_data import arrays, train
from .curve_fit import targets
from .selection_audit import BASES, DEST, equations, gram, score, solution


def run(name):
    source = DEST / f"{name}.json"
    audit = read(source)
    data = train(name)
    D, Y = arrays(name, data)
    X = D[:, :, :702]
    y = targets(D, Y)["local" if name == "nacl" else "three"]
    groups = np.array([int(a.info["group_id"]) for a in data])
    full = np.arange(len(data))
    G, b = gram(X, y, full)
    result = []
    for seed, m in audit["melts"].items():
        idx = np.array(m["results"]["all"]["indices"])
        test = np.array(m["test"])
        if not np.array_equal(idx, full[groups != int(seed)]) or not np.array_equal(
            test, full[groups == int(seed)]
        ):
            raise ValueError("Changed split")
        g, z = gram(X, y, test)
        eq = equations(X, y, idx, G - g, b - z)
        scores = {}
        for k in BASES:
            rec = m["results"]["all"]["scores"][str(k)]
            w, offset = solution(eq, k, rec["ridge"])
            d = X[test, :, :k] @ w - y[test]
            d[:, 0] += offset
            np.testing.assert_allclose(score(d)["rmse"], rec["all"]["rmse"], rtol=1e-6)
            scores[str(k)] = np.mean(d[:, 1:] ** 2, axis=1) ** 0.5
        for j, i in enumerate(test):
            a = data[i]
            if a.info["variant"] != "original":
                continue
            cid = a.info["config_id"]
            label = "legacy"
            if cid.startswith(name + "-"):
                label = (
                    "fixed" if int(cid.split("-")[2]) in (12500, 17500) else "diverse"
                )
            result.append(
                {
                    "id": cid,
                    "melt": seed,
                    "sampling": label,
                    "peak_force": float(np.linalg.norm(a.get_forces(), axis=1).max()),
                    **{k: float(v[j]) for k, v in scores.items()},
                }
            )
    write(
        DEST / f"{name}-frames.json",
        {"source": sha256(__file__), "audit": sha256(source), "frames": result},
    )
    for label in ("fixed", "diverse", "top_quartile", "lower_three"):
        threshold = np.percentile([r["peak_force"] for r in result], 75)
        rows = [
            r
            for r in result
            if r["sampling"] == label
            or (label == "top_quartile" and r["peak_force"] >= threshold)
            or (label == "lower_three" and r["peak_force"] < threshold)
        ]
        print(
            name,
            label,
            len(rows),
            *[
                round(float(np.mean([r[str(k)] ** 2 for r in rows]) ** 0.5), 6)
                for k in BASES
            ],
            flush=True,
        )


if __name__ == "__main__":
    for salt in ("nacl", "mgcl2"):
        run(salt)
