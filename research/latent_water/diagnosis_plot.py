"""Visualize paired coverage and effects of targeted updates."""

import matplotlib
import numpy as np
from compact_mlff.study.storage import read

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot():
    data = read("evidence/hybrid/diagnosis.json")
    c = data["coverage"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    blue, orange = "#345483", "#b35425"
    x = np.arange(2)
    a = axes[0]
    rates = [100 * c[k]["hard_larger"] for k in ("radial", "latent")]
    a.bar(x, rates, color=blue, width=0.56)
    a.axhline(50, ls=":", c="black")
    for i, v in enumerate(rates):
        a.text(i, v + 2, f"{v:.1f}%", ha="center")
    a.set(
        ylim=(0, 112),
        title="Farther from training data",
        ylabel="Share of 304 matched pairs (%)",
    )
    a.set_xticks(x, ["Neighbor\ndistances", "Learned\nfeatures"])
    for a, key, title in zip(
        axes[1:],
        ["original_spikes", "valid"],
        ["16 difficult training atoms", "158 validation frames"],
        strict=True,
    ):
        modes = ["before", "uniform", "readout", "focus"]
        vals = [data[m]["metrics"][key] for m in modes]
        if key == "valid":
            vals = [v["rmse"] for v in vals]
        changes = 100 * (np.array(vals[1:]) / vals[0] - 1)
        a.bar(
            np.arange(3),
            changes,
            color=[blue if v < 0 else orange for v in changes],
            width=0.6,
        )
        a.axhline(0, c="black", lw=0.8)
        a.set_xticks(
            np.arange(3), ["Random", "Focused\nhead only", "Focused\nall weights"]
        )
        a.set(
            title=title,
            ylabel=(
                "Mean vector error" if key == "original_spikes" else "Component RMSE"
            )
            + " change (%)",
        )
        for i, v in enumerate(changes):
            a.annotate(
                f"{v:+.1f}%",
                (i, v),
                xytext=(0, 5 if v >= 0 else -12),
                textcoords="offset points",
                ha="center",
            )
        a.margins(y=0.16)
    for a in axes:
        a.spines[["right", "top"]].set_visible(False)
    fig.suptitle(
        "Water hybrid  |  Seed 37123  |  128 extra updates on training frames only"
    )
    fig.savefig("evidence/hybrid/diagnosis.png", dpi=135)


if __name__ == "__main__":
    plot()
