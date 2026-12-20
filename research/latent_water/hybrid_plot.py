"""Show the performance trade-off and upper tails, preserving each seed."""

import matplotlib
import numpy as np
from compact_mlff.study.storage import read

from hybrid_report import OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot():
    models = ["mace", "cueq", "hybrid", "l", "moe"]
    labels = ["MACE", "MACE + cuEq", "Hybrid 48K", "Dense 25K", "MoE 10K"]
    colors = ["#445b83", "#445b83", "#007d71", "#a36b18", "#bd5539"]
    timing = read(OUT / "timing.json")
    data = [read(OUT / f"seed-{s}.json") for s in (37123, 37124)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for k, name in enumerate(models):
        value = timing[name]["replay_ms"]
        left.barh(k, value, color=colors[k], height=0.56)
        left.text(value + 0.15, k, f"{value:.2f}", va="center")
        if name == "mace":
            continue
        errors = []
        for idx, record in enumerate(data):
            seed = 37123 + idx
            if name == "hybrid":
                d = record["tails.json"]
            else:
                source = "mace" if name == "cueq" else f"{name}-{seed}"
                d = read(f"evidence/capacity/tails/{source}.json")
            errors.append(sorted(r["frame_rmse"] for r in d["frames"]))
        x = 100 * np.arange(1, 159) / 158
        y = np.array(errors)
        right.plot(x, y.mean(0), c=colors[k], lw=2, label=labels[k])
        right.fill_between(x, y.min(0), y.max(0), color=colors[k], alpha=0.16)
    left.set_yticks(range(len(models)), labels)
    left.set(
        xlabel="Energy and forces (ms per frame)",
        title="CUDA graph replay",
        xlim=(0, 13.4),
    )
    left.invert_yaxis()
    right.set(
        xlim=(50, 100),
        xlabel="Validation frame percentile",
        ylabel="Force component RMSE (eV/Å)",
        title="Upper half of the error distribution",
    )
    right.legend(frameon=False, loc="upper left")
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=0.18)
        axis.set_axisbelow(True)
    fig.suptitle(
        "64 waters  |  RTX A6000  |  FP64  |  Fixed neighbors for timing", fontsize=13
    )
    fig.savefig(OUT / "comparison.png", dpi=150)


if __name__ == "__main__":
    plot()
