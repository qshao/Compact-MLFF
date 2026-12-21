"""Locate unseen order failures and distinguish slope reversals from attraction."""

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from ..switched import score
from .plan import OUT, ROOT


def run():
    raw = score.design()
    old = raw[0]
    keys = old[5]
    results = read(OUT / "results.json")
    report = {}
    for mode, arms in results.items():
        _, _, P, c = score.arrays(mode, raw)
        for arm, data in arms.items():
            observations = np.full_like(c, np.nan)
            for k, fold in enumerate(data["folds"]):
                folder = ROOT if arm == "original" else OUT / arm
                b = read(folder / f"fold-{k}-{mode}.json", fold["model"])
                test = np.isin(keys, fold["held"])
                observations[test] = (
                    P[test] @ np.r_[b["fit"]["weights"], b["extra"]] + c[test]
                )
                f = observations[test].reshape(-1, 3)
                np.testing.assert_allclose(
                    min(f[:, 2].min(), (-np.diff(f, axis=1)).min()),
                    fold["unseen_order_min"],
                    atol=1e-6,
                )
            triples = observations.reshape(-1, 3)
            if not np.isfinite(triples).all():
                raise ValueError("Missing contact")
            failures = [
                {
                    "melt": int(keys[i * 3]),
                    "pair": ["MgMg", "MgCl", "ClCl"][i % 3],
                    "forces": v.tolist(),
                }
                for i, v in enumerate(triples)
                if v[-1] < 0.25 or np.any(-np.diff(v) < 0.25 - 1e-5)
            ]
            report[f"{mode}-{arm}"] = {
                "minimum": float(observations.min()),
                "exceptions": failures,
            }
    write(OUT / "contacts.json", {"checks": report, "code": sha256(__file__)})


if __name__ == "__main__":
    run()
