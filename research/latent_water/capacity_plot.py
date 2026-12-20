"""Display the paired validation errors and routing diagnostics."""

import matplotlib
import numpy as np
from compact_mlff.study.storage import read

from capacity_report import DEST

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot():
    data = read(DEST / "outcomes.json")
    archive = read(DEST / "archives.json")["models"]
    seeds = [37123, 37124]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.2, 4.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.4, 1, 1.1]},
    )
    ax, gate, impact = axes
    blue, green = "#275d97", "#008377"
    for names, color, label in [
        (["xs", "s", "m", "l", "xl"], blue, "Dense models"),
        (["moe"], green, "MoE"),
    ]:
        x = [data[f"{n}-37123"]["fit"]["parameters"] / 1000 for n in names]
        y = np.array(
            [[data[f"{n}-{s}"]["fit"]["force_eV_A"] for n in names] for s in seeds]
        )
        ax.errorbar(
            x,
            y.mean(0),
            yerr=np.ptp(y, axis=0) / 2,
            fmt="o-" if len(names) > 1 else "D",
            color=color,
            capsize=4,
            label=label,
        )
    for n, style in [("mace", "--"), ("qnep", ":")]:
        ax.axhline(
            archive[n]["force_eV_A"],
            color="#5e6470",
            linestyle=style,
            label={"mace": "MACE", "qnep": "qNEP"}[n],
        )
    ax.set(
        xscale="log",
        xlabel="Parameters (thousands)",
        ylabel="Force RMSE (eV/Å)",
        title="All 158 validation frames",
    )
    ax.set_xticks([1.5, 5, 10, 25, 60], ["1.5", "5", "10", "25", "60"])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=8)
    colors = ["#417ab1", "#dc8829", "#008377", "#976096"]
    diag = [data[f"moe-{s}"]["diagnostics"] for s in seeds]
    weights = np.array([d["routing"]["by_species"] for d in diag]).reshape(4, 4)
    for i, color in enumerate(colors):
        gate.bar(
            np.arange(4),
            weights[:, i],
            bottom=weights[:, :i].sum(1),
            color=color,
            label=f"E{i + 1}",
        )
    gate.set_xticks(range(4), ["H", "O", "H", "O"])
    gate.set(
        ylim=(0, 1), title="Mean routing weights", xlabel="Seed 1             Seed 2"
    )
    gate.legend(
        ncol=4,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
        handlelength=1,
        columnspacing=0.7,
    )
    for i, d in enumerate(diag):
        diff = [
            d["ablation"][k]["force_rmse"] - d["base_force_rmse"]
            for k in ["omit_0", "omit_1", "omit_2", "omit_3", "uniform"]
        ]
        impact.bar(
            np.arange(5) + (i - 0.5) * 0.38,
            diff,
            width=0.38,
            color=colors + ["#747980"],
            alpha=0.55 + i * 0.45,
            label=f"Seed {i + 1}",
        )
    impact.text(
        0.02,
        0.98,
        "Light = seed 1     Dark = seed 2",
        transform=impact.transAxes,
        va="top",
        fontsize=9,
    )
    impact.set_ylim(top=0.32)
    impact.set_xticks(range(5), ["E1", "E2", "E3", "E4", "Equal"])
    impact.axhline(0, color="#222222", lw=0.8)
    impact.set(
        title="Change in force RMSE",
        ylabel="Δ RMSE (eV/Å)",
        xlabel="Omit one expert or equalize gates",
    )
    for a in axes:
        a.spines[["right", "top"]].set_visible(False)
    fig.suptitle(
        "64 waters  |  Two seeds  |  Routing and ablations use 12 validation frames",
        fontsize=13,
    )
    fig.savefig(DEST / "capacity.png", dpi=140)


if __name__ == "__main__":
    plot()
