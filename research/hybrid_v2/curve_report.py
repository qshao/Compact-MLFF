"""Make a flat table and fixed-architecture learning curves from the frozen replay."""

import csv

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

from compact_mlff.study.storage import read

from .curve_data import OUT, SIZES, SPEC


def report(folder=OUT):
    data = read(folder / "metrics.json")
    records = []
    for name in SPEC:
        frozen = read(folder / f"{name}-freeze.json", data[name]["freeze"])
        for size, run in frozen["runs"].items():
            for key, p in run["fits"].items():
                row = data[name]["runs"][size][key]
                records.append(
                    {
                        "system": name,
                        "subset": size,
                        "frames": len(run["indices"]),
                        "melts": run["melts"],
                        "model": key,
                        "selected": key == run["selected"],
                        "ridge": p["ridge"],
                        "train_rmse": p["train"]["rmse"],
                        "grouped_rmse": p["cv"]["rmse"],
                        **{
                            k: row.get(k)
                            for k in [
                                "rmse",
                                "p75",
                                "p95",
                                "max",
                                "energy_meV_atom",
                                "static_pass",
                                "stress_max",
                                "response",
                            ]
                        },
                    }
                )
    with (folder / "curves.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": "#152d3b",
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.65))
    fig.subplots_adjust(top=0.72, left=0.085, right=0.97, bottom=0.19, wspace=0.23)
    fig.text(
        0.045,
        0.925,
        "How force accuracy changes with training size",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.045,
        0.857,
        "Development force RMSE per Cartesian component (eV/Å)    •    Lower is better",
        fontsize=11,
        color="#486171",
    )
    for ax, (name, mode, title) in zip(
        axes,
        [
            ("nacl", "local", "NaCl  /  local"),
            ("mgcl2", "three", "MgCl₂  /  three dipole iterations"),
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#deeaec")
        ax.tick_params(length=0, pad=6)
        ax.set_xticks(range(4), SIZES)
        ax.set_xlabel("Training configurations", labelpad=8)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        for basis, color, marker in [
            ("radial", "#a65312", "^"),
            ("angular", "#2857a0", "o"),
            ("expanded", "#008172", "s"),
        ]:
            values = [
                data[name]["runs"][str(n)][basis + "_" + mode]["rmse"] for n in SIZES
            ]
            ax.plot(
                range(4),
                values,
                label=basis.capitalize(),
                lw=2,
                marker=marker,
                color=color,
            )
        ax.axhline(0.05, label="Target  0.05", color="#667483", ls="--", lw=1.2)
        ax.set_ylim(bottom=min(0.04, ax.get_ylim()[0]))
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.975, 0.857),
        ncol=4,
        frameon=False,
    )
    fig.savefig(folder / "learning-curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    report()
