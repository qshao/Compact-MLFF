"""Verify the provenance of the grouped comparison and generate its table."""

import hashlib
import json
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(folder):
    here = Path(__file__).resolve().parent
    results = json.loads((folder / "results.json").read_text())
    timing = json.loads((folder / "timing.json").read_text())
    for key, file in (("cache", "complete.json"), ("plan", "plan.json")):
        if results[key] != digest(folder / file):
            raise ValueError("Changed cache manifest")
    if timing["code"] != digest(here / "benchmark.py") or results["code"] != digest(
        here / "compare.py"
    ):
        raise ValueError("Changed code")
    models = results["models"]
    if set(models) != set(timing["ms"]) or len(models) != 9:
        raise ValueError("Incomplete comparison")
    table = [
        "# Four-fold MgCl₂ development results",
        "",
        "The response column is central Mg force-change vector RMSE. Force RMSE uses individual components. Maximum and P95 use atomic vector norms. Force units are eV/Å, stiffness units are eV/Å² and energy units are meV/atom. Wins count folds with lower response error than the three-iteration baseline.",
        "",
        "| Mode | Response | Force RMSE | P95 | Maximum | Stiffness | Energy | Wins | CPU ms | Failed point gates |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in sorted(models, key=lambda k: models[k]["all"]["response"]):
        row = models[name]
        if (
            len(row["folds"]) != 4
            or min(f["min_contact"] for f in row["folds"]) < 0.25 - 1e-5
        ):
            raise ValueError("Missing or infeasible fit")
        m = row["all"]
        failed = ", ".join(k for k, v in row["gates"].items() if v != "pass") or "none"
        table.append(
            f"| {name} | {m['response']:.6f} | {m['rmse']:.5f} | {m['p95']:.5f} | {m['max']:.5f} | {m['stiffness_rmse']:.5f} | {m['energy_meV_atom']:.3f} | {row['wins_vs_three'] if name != 'three' else '—'} | {timing['median_ms'][name]:.1f} | {failed} |"
        )
    table.extend(
        [
            "",
            "[Methods and limitations](README.md) · [Fold data](results.json) · [Single-point timings](timing.json)",
            "",
        ]
    )
    return "\n".join(table)


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
