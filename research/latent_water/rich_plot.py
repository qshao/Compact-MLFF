"""Plot paired validation and end-to-end LAMMPS results from archived JSON."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("evidence/rich")


def plot():
    seeds = [
        json.loads((ROOT / f"seed-{s}.json").read_text())["models"]
        for s in (37123, 37124)
    ]
    scale = json.loads((ROOT / "scaling.json").read_text())["results"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ["#354c75", "#a05322", "#007c76"]
    names = ["Angular", "Angular + chemistry", "Combined + replay"]
    for k, arm in enumerate(("angular", "rich", "targeted")):

        def metrics(t):
            v = t["atom_vector"]
            return np.array(
                [t["component_rmse"], v["p75"], v["p95"], v["p99"], v["max"]]
            )

        delta = np.array(
            [
                100 * (metrics(s[arm]["tails"]) / metrics(s["control"]["tails"]) - 1)
                for s in seeds
            ]
        )
        x = np.arange(5) + (k - 1) * 0.22
        axes[0].vlines(x, delta.min(0), delta.max(0), color=colors[k], lw=2)
        axes[0].scatter(
            np.tile(x, 2), delta.flatten(), s=24, c=colors[k], label=names[k]
        )
    ax = axes[0]
    ax.axhline(0, color="#686868", lw=1)
    ax.set_xticks(range(5), ["RMSE", "P75", "P95", "P99", "Max"])
    ax.set_ylabel("Change vs. matched control (%)")
    ax.set_title("Validation force errors · two seeds")
    ax.legend(fontsize=8, loc="best")
    ax = axes[1]
    sizes = [64, 128, 256, 512, 1024]
    for arm, c, label in [
        ("control", colors[0], "Control"),
        ("rich", colors[2], "Angular + chemistry, CUDA"),
    ]:
        y = [scale[f"{arm}-{n}"]["mean_ms"] for n in sizes]
        ax.plot(sizes, y, "o-", color=c, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, list(map(str, sizes)))
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Milliseconds per MD step")
    ax.set_xlabel("Water molecules")
    ax.set_title("LAMMPS · 2,000 steps per box")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.text(
        0.5,
        0.02,
        "Lower is better. RMSE uses force components. Percentiles and maximum use atomic vector errors.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(ROOT / "comparison.png", dpi=160)


if __name__ == "__main__":
    plot()
