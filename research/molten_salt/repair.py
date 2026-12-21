"""Equal-size training ablation with an independent development stress path."""

import sys

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as load

from audit_qe import audit
from ion_fit import data, fit_arm, metrics, restore
from ion_model import Ionic
from nacl_package import PACKAGE, predict
from reference import BASE, point, recipe
from salt_common import OUT, lease, read, sha256, write
from sodium_stress import DEST, DISTANCES, SOURCE, compress

ROOT = OUT / "ms2/equal-budget"
ORDINARY = (
    "7401-19800",
    "7401-14500",
    "7402-11350",
    "7402-10650",
    "7403-19750",
    "7403-13750",
)
VALID = "7404-14300"


def dataset():
    train = {a.info["config_id"]: a for a in load(PACKAGE / "train.extxyz", ":")}
    base = [a for k, a in train.items() if k not in ORDINARY]
    if len(base) != 34 or any(a.info["role"] != "train" for a in base):
        raise ValueError("Base")
    comparison = read(DEST / "comparison.json")
    targeted = []
    for key in SOURCE:
        for r, rec in zip(DISTANCES, comparison[key], strict=True):
            a = compress(train[key], r)[0]
            p = DEST / key / str(r)
            y = read(p / "result.json", rec["receipt"])
            np.testing.assert_allclose(
                a.positions, read(p / "identity.json")["positions"], rtol=0, atol=1e-9
            )
            a.calc = SinglePointCalculator(
                a, energy=y["energy"], forces=np.array(y["forces"])
            )
            a.info["config_id"] = f"{key}-{r}"
            targeted.append(a)
    return {
        "ordinary": base + [train[k] for k in ORDINARY],
        "targeted": base + targeted,
    }


def run(gpu):
    model = Ionic()
    results = {}
    for name, batch in dataset().items():
        X, y = data(batch, model, OUT / "ms2/cache")
        groups = np.array([a.info["group_id"] for a in batch])
        fit = fit_arm(X, y, groups, "local", model)
        results[name] = {"fit": fit, "ids": [a.info["config_id"] for a in batch]}
    write(
        ROOT / "freeze.json",
        {
            "results": results,
            "diagnostic": VALID,
            "distances": DISTANCES,
            "code": sha256(__file__),
        },
    )
    valid = load(PACKAGE / "validation.extxyz", ":")
    a = next(a for a in valid if a.info["config_id"] == VALID)
    if str(a.info["group_id"]) != "7404":
        raise ValueError("Development only")
    X, y = data(valid, model, OUT / "ms2/cache")
    paths = []
    for r in DISTANCES:
        b, i, j, u = compress(a, r)
        folder = ROOT / VALID / str(r)
        with lease(gpu):
            label = point(b, folder, BASE, profile=recipe(BASE), timeout=3600)
        write(folder / "audit.json", audit(folder))
        paths.append((b, i, j, u, label))
    out = {}
    for name, v in results.items():
        m = restore(v["fit"])
        ordinary = metrics(valid, X, y, v["fit"])
        records = []
        for (b, i, j, u, label), r in zip(paths, DISTANCES, strict=True):
            f = predict(b, m)[1]
            g = np.array(label["forces"])
            records.append(
                {
                    "distance": r,
                    "qe": float((g[j] - g[i]) @ u * 0.5),
                    "predicted": float((f[j] - f[i]) @ u * 0.5),
                    "max_vector": float(np.linalg.norm(f - g, axis=1).max()),
                }
            )
        out[name] = {"development": ordinary, "stress": records}
    write(ROOT / "comparison.json", out)
    print(out)


if __name__ == "__main__":
    from dispatch import wait
    wait([DEST / "comparison.json"], 3)
    run(int(sys.argv[1]))
