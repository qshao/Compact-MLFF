"""CPU-only postprocessing as checkpoints arrive from persistent GPU workers."""

import time
from pathlib import Path

from compact_mlff.study.storage import read

from capacity_plot import plot
from capacity_report import collect, table
from capacity_scope import run as scope
from capacity_tails import DEST
from capacity_tails import run as tails


def refresh():
    tails()
    scope()
    lines = [
        "# Validation force errors by checkpoint",
        "",
        "All errors are in eV/Å. Overall RMSE pools Cartesian components. Percentiles and worst 5% use per-frame component RMSE. The last column is the largest Euclidean error for any one atom. Each row uses the same 158 validation frames.",
        "",
        "| Model | Overall | P75 | P95 | P99 | Worst 5% mean | Max frame | Max atom |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in sorted(DEST.glob("*.json")):
        d = read(p)
        f = d["frame_rmse"]
        values = [
            d["component_rmse"],
            f["p75"],
            f["p95"],
            f["p99"],
            f["worst_5pct_mean"],
            f["max"],
            d["atom_vector"]["max"],
        ]
        lines.append(f"| {p.stem} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    output = DEST.parent / "TAILS.md"
    tmp = output.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(output)


if __name__ == "__main__":
    roots = [Path(f"runs/capacity{i}") for i in range(2)]
    while True:
        done = all((root / "mace.json").exists() for root in roots)
        pending = any(
            not (DEST / (p.parent.name + ".json")).exists()
            for root in roots
            for p in root.glob("*/fit.json")
        )
        if pending or done or not (DEST.parent / "TAILS.md").exists():
            refresh()
        if done:
            collect()
            table()
            plot()
            print("Capacity report complete", flush=True)
            break
        time.sleep(90)
