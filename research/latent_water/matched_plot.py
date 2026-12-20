"""Plot measured callback and integration throughput, including neighbor rebuilds."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compact_mlff.study.storage import read

from matched_report import OUT


def plot():
    records = read(OUT / "results.json")
    sizes = sorted(map(int, records))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.35))

    def times(name):
        return np.asarray([records[str(s)]["results"][name]["ms_step"] for s in sizes])

    for key, label, color in [
        ("mace", "MACE", "#b5562b"),
        ("cueq", "MACE + cuEq", "#5166a0"),
        ("hybrid", "Hybrid", "#007566"),
    ]:
        y = times(key)
        axes[0].plot(sizes, y, "o-", label=label, color=color)
        if key != "hybrid":
            speed = y / times("hybrid")
            axes[1].plot(sizes, speed, "o-", label=label, color=color)
            for x, v in zip(sizes, speed, strict=True):
                axes[1].annotate(
                    f"{v:.2f}×",
                    (x, v),
                    xytext=(0, 8 if key == "mace" else -15),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=color,
                )
    axes[0].set_yscale("log", base=2)
    axes[0].set_yticks(
        [4, 8, 16, 32, 64, 128, 256], ["4", "8", "16", "32", "64", "128", "256"]
    )
    axes[0].set_ylabel("Milliseconds per MD step")
    axes[0].set_title("Full LAMMPS step time")
    axes[1].set_title("Hybrid speedup over each MACE version")
    axes[1].set_ylabel("Speed ratio")
    axes[1].set_ylim(1, 7)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, list(map(str, sizes)))
        ax.set_xlabel("Water molecules")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.18)
    fig.text(
        0.5,
        0.025,
        "2,000 NVE steps per run  ·  0.25 fs  ·  FP64  ·  RTX A6000  ·  shared LAMMPS callback",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "throughput.png", dpi=160)


if __name__ == "__main__":
    plot()
