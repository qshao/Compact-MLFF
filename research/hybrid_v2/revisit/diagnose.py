"""Locate worst excluded training atoms and measure the support of like-ion splines."""

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .fit import MODES, OUT, design, original, prior
from .scan import vector


def run():
    raw = original.score.design()
    data = raw[0][0]
    p = raw[0][6]
    groups = np.array(p["split"])
    R = prior.load()[0]
    L = design.load()[0]
    X, y, _, _ = original.score.arrays("dense", raw)
    # Evaluate all models in the same full basis, restoring the fixed cores once.
    columns = np.concatenate(
        [X[:, :, :702], L[:, :, :3], R, L[:, :, 3:], X[:, :, 711:]], axis=2
    )
    target = y + L[:, :, :3].sum(2)
    results = read(OUT / "results.json")
    report = {}
    for mode in MODES:
        err = np.zeros_like(y)
        for k, fold in enumerate(results[mode]["folds"]):
            test = groups == k
            params = read(OUT / f"fold-{k}-{mode}.json", fold["model"])
            err[test] = columns[test] @ vector(params) - target[test]
        norms = np.linalg.norm(err[:, 1:].reshape(len(data), -1, 3), axis=2)
        i, j = np.unravel_index(norms.argmax(), norms.shape)
        np.testing.assert_allclose(norms.max(), results[mode]["archive_max"], atol=1e-8)
        a = data[i]
        r = a.get_distances(j, range(len(a)), mic=True)
        r[j] = np.inf
        report[mode] = {
            "id": a.info["config_id"],
            "atom": int(j),
            "element": a[j].symbol,
            "distance": {
                s: float(r[a.numbers == z].min()) for z, s in [(12, "Mg"), (17, "Cl")]
            },
            "error": float(norms.max()),
        }
    support = (L[:, 0, 3:].reshape(len(data), 2, 3, 3).sum(-1) > 0).sum(0)
    write(
        OUT / "diagnosis.json",
        {
            "worst": report,
            "frames_in_support": support.tolist(),
            "code": sha256(__file__),
        },
    )


if __name__ == "__main__":
    run()
