"""Collect separate development diagnostics. Missing evidence never clears a gate."""

import numpy as np

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import check_limits, liquid_profile
from compact_mlff.study.storage import read, sha256, write

from ..ms8.information import BASE, collect, frames
from .trial import OUT

POINT = {"energy_meV_atom": 5, "rmse": 0.1, "p95": 0.35, "max": 0.8}


def run():
    comparison = read(OUT / "comparison.json")
    results = {}
    signals = {}
    for name, cutoff in [("nacl", 3.5), ("mgcl2", 3.15)]:
        folder = OUT / name
        record = read(folder / "screen.json")
        report = collect.verify(BASE, name)
        data = frames(name, "evaluation", report)
        start = data[0]
        sites = [a.info["site"] for a in data[::2]] if name == "mgcl2" else None
        reference = landscape(
            [a.get_forces() for a in data], displacements(data), sites
        )
        signals[name] = {}
        for metric in ("response", "stiffness_rmse", "delta_vector_rmse"):
            if metric in reference:
                ref = reference[metric]
                error = record["metrics"][metric]
                signals[name][metric] = {
                    "reference_rms": ref,
                    "error_rms": error,
                    "ratio": error / ref if ref else None,
                }
        k = np.array(reference["stiffness_errors"])
        signals[name]["reference_secants"] = k.tolist()
        fitted = k + np.array(record["metrics"]["stiffness_errors"])
        np.testing.assert_allclose(
            fitted, [np.mean(path["secants"]) for path in record["paths"]], atol=1e-7
        )
        signals[name]["predicted_secants"] = fitted.tolist()

        profiles = []
        for run in record["nve"]:
            dt = run["dt_fs"]
            state = read(folder / f"nve-{dt}.json")
            if (
                len(state["rows"]) != run["steps"]
                or state["identity"] != record["paths"][0]["identity"]
            ):
                raise ValueError("Mismatched NVE evidence")
            series = [start]
            for row in state["rows"]:
                a = start.copy()
                a.positions[:] = row["x"]
                series.append(a)
            run["passed"] = (
                dt * run["steps"] == 40
                and run["min_A"] >= 1.4
                and run["peak_meV_atom"] <= 2
            )
            profiles.append(liquid_profile(series, dt_fs=dt, cutoff=cutoff, rmax=5.5))
        digests = []
        for receipt in report["evaluation"]["evaluation"]["receipts"]:
            digests.append(receipt["result"])
        missing = []
        for row in read(BASE / f"{name}-evaluation.json")["rows"]:
            folder0 = BASE / "qe" / row["id"]
            raw = read(folder0 / "result.json")
            if sha256(folder0 / "result.json") not in digests:
                raise ValueError("Unverified reference")
            if not any(
                k.startswith("stress") and v is not None for k, v in raw.items()
            ):
                missing.append(row["id"])
        record["missing_stress"] = missing
        record["point_gates"] = check_limits(record["metrics"], POINT)
        record["gradient_max"] = max(p["max_gradient_error"] for p in record["paths"])
        record["profiles"] = profiles
        results[name] = record
        print(
            name,
            record["point_gates"],
            len(missing),
            record["gradient_max"],
            record["nve"],
        )
    baseline = comparison["models"]["baseline"]
    for key, model in comparison["models"].items():
        model["point_gates"] = check_limits(model["all"], POINT)
        model["wins"] = {
            metric: sum(
                f["metrics"][metric] < base["metrics"][metric]
                for f, base in zip(model["folds"], baseline["folds"], strict=True)
            )
            for metric in ("response", "stiffness_rmse", "rmse", "max")
        }
        print(key, model["wins"], model["point_gates"])
    write(OUT / "signals.json", signals)
    write(OUT / "screens.json", results)
    write(OUT / "loss.json", comparison)


if __name__ == "__main__":
    run()
