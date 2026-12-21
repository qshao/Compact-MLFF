"""Recompute packaged MS3 and MS4 predictions without fitting or opening test data."""

import numpy as np

from .salts_v2 import HERE, evaluate, read, sha256


def compare(actual, expected):
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Metric keys changed")
        for key, value in actual.items():
            compare(value, expected[key])
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)


def run():
    root = HERE / "inorganic"
    results = read(root / "results.json")
    frozen = read(root / "freeze.json", results["freeze"])
    for name, digest in frozen["inputs"].items():
        if sha256(HERE.parent / name) != digest:
            raise ValueError(name)
    for stage in (3, 4):
        record = frozen[str(stage)]
        fits = record["fits"]
        if fits[record["selected"]]["cv_loss"] != min(
            f["cv_loss"] for f in fits.values()
        ):
            raise ValueError("Selection mismatch")
        compare(evaluate(stage, record), results[str(stage)])
        print(f"MS{stage} verified {len(fits)} fits")
    dynamics = read(root / "dynamics.json")
    if dynamics["freeze"] != results["freeze"] or dynamics["source"] != sha256(
        HERE / "salt_dynamics.py"
    ):
        raise ValueError("Changed dynamics inputs")
    for rec in dynamics["trials"].values():
        ok = (
            len(rec["drift_meV_atom"]) == 100
            and max(map(abs, rec["drift_meV_atom"])) <= 2
            and rec["min_A"] >= 1.4
            and rec["contact"][-1][1] > 0
        )
        if ok != rec["stable"] or not rec["ms_step"] > 0:
            raise ValueError("Invalid trajectory summary")


if __name__ == "__main__":
    run()
