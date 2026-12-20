"""Verify the local development records and export a portable summary."""

from pathlib import Path

import matplotlib
import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.study.storage import read, write

from archived_comparison import compare
from common import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def archives():
    result = compare()
    for key, folder in (
        ("mace", "mace_selected_001"),
        ("maceles", "maceles_001/models"),
    ):
        path = ROOT / f"runs/research_{folder}/water_validation_selected.model"
        row = result["models"][key]
        if sha256(path) != row["model"]:
            raise ValueError(path)
        # Only use the trusted, locally trained and hash-verified P6 checkpoints.
        model = torch.load(path, map_location="cpu", weights_only=False)
        row["parameters"] = sum(p.numel() for p in model.parameters())
    return result


def plot(rows, dest):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, title in zip(
        axes,
        ("stretch", "transfer"),
        ("O–H stretch", "H displacement between two waters"),
    ):
        for name, color in zip(
            ("morse", "order", "angular"), ("#4273aa", "#dc801b", "#148372")
        ):
            curves = [v["checks"][key] for k, v in rows.items() if k.startswith(name)]
            x = curves[0]["r_A"]
            y = np.array([c["delta_eV"] for c in curves])
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.16)
            ax.plot(x, y.mean(0), color=color, label=name)
        ax.set(title=title, xlabel="Donor O–H distance (Å)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Energy relative to 0.97 Å (eV)")
    axes[0].legend(frameon=False)
    fig.suptitle(
        "Synthetic fixed geometries  |  two-seed range  |  no reference labels"
    )
    fig.savefig(dest / "scans.png", dpi=150)


def main():
    fits, md, dest = map(Path, ("runs/bonds", "runs/bondmd", "evidence/bonding"))
    train = read(fits / "protocol.json")
    protocol = read(md / "protocol.json")
    for sources in (train["sources"], protocol["scripts"]):
        for path, digest in sources.items():
            if sha256(Path(path)) != digest:
                raise ValueError(path)
    if read(fits / "fits.json") != protocol["fits"]:
        raise ValueError("Fit manifest mismatch")
    records = read(md / "complete.json")
    rows = {}
    for variant in train["variants"]:
        for seed in train["seeds"]:
            key = f"{variant}-{seed}"
            fit = read(fits / key / "fit.json", protocol["fits"][key])
            if sha256(fits / key / "model.pt") != fit["model"]:
                raise ValueError(key)
            row = {"fit": fit, "nve": {}}
            path = f"{key}/checks.json"
            row["checks"] = read(md / path, records[path])
            for i in ("0", "7"):
                path = f"{key}/{i}/result.json"
                row["nve"][i] = read(md / path, records[path])
            rows[key] = row
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "archives.json", archives())
    write(
        dest / "protocol.json",
        dict(
            train=train,
            evaluation=protocol,
            records=records,
            parity={v: read(fits / f"{v}.json") for v in train["variants"]},
        ),
    )
    write(dest / "outcomes.json", rows)
    plot(rows, dest)


if __name__ == "__main__":
    main()
