"""Compare internal model variants and apply a conservative development filter."""

import json
import math
import sys
from hashlib import sha256
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def shortlist(models, medians):
    """Cheapest measured adaptive policy passing accuracy and reference cost limits."""
    eligible = []
    for m in ("light", "sparse", "medium"):
        r = models[m]
        if (
            all(
                r["gates"].get(k) == "pass"
                for k in ("rmse", "energy_meV_atom", "p95", "max")
            )
            and r["all"]["response"] <= models["three"]["all"]["response"]
            and 0 < medians[m] < medians["coupled8"]
            and math.isfinite(medians["coupled8"])
        ):
            eligible.append(m)
    return min(eligible, key=medians.get, default=None)


def build(folder):
    here = Path(__file__).resolve().parent
    results = read(folder / "results.json")
    screen = read(folder / "screen.json")
    models = results["models"]
    med = screen["median"]
    if results["code"] != digest(here / "compare.py") or screen["code"] != digest(
        here / "screen.py"
    ):
        raise ValueError("Changed evaluator")
    for key, p in (("cache", "complete.json"), ("plan", "plan.json")):
        if results[key] != digest(folder / p):
            raise ValueError("Changed inputs")
    lines = [
        "# Adaptive hybrid results",
        "",
        "Whole-melt development folds on MgCl₂. Forces are in eV/Å. Time is median CPU milliseconds per energy and force call on 96 atoms. Active percentage counts every ion with a positive gate, including partial activation.",
        "",
        "| Variant | Active | Force RMSE | P95 | Worst | Mg response | CPU ms | Failed gates |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key in ["light", "sparse", "medium", "three", "coupled8"]:
        row = models[key]
        m = row["all"]
        active = "—"
        if "routing" in row:
            if screen["checks"][key]["fit"] != digest(folder / f"{key}.json"):
                raise ValueError("Changed model")
            active = f"{row['routing']['active']:.1%}"
        failed = ", ".join(k for k, v in row["gates"].items() if v != "pass") or "none"
        lines.append(
            f"| {key} | {active} | {m['rmse']:.5f} | {m['p95']:.5f} | {m['max']:.5f} | {m['response']:.6f} | {med[key]:.1f} | {failed} |"
        )
    chosen = shortlist(models, med)
    lines += [
        "",
        f"Development shortlist candidate — {chosen or 'none'}. The filter requires passing the four original pointwise gates, central Mg response error no higher than three iterations, and lower measured cost than full coupling. No automatic promotion.",
        "",
        "## Short NVE checks on the sparse model",
        "",
    ]
    for row in read(folder / "nve.json"):
        lines.append(
            f"* {row['dt_fs']} fs × {row['steps']} steps. {row['switches']} individual changes of active status, {row['peak_meV_atom']:.6f} meV/atom peak energy excursion and {row['min_A']:.3f} Å closest contact."
        )
    lines += [
        "",
        "[Methods](README.md) · [Folds](evidence/results.json) · [Timings](evidence/screen.json) · [Hindsight limits](evidence/oracle.json)",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
