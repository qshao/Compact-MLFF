"""Does the benefit estimate discriminate within each species on excluded melts?"""

import numpy as np
import torch

from compact_mlff.physics import benefit
from compact_mlff.study.storage import read, write

from .features import BUDGETS, target
from .prepare import OUT, fetch


def run():
    with fetch("features") as archive:
        x, z = archive["x"], archive["z"]
    split = np.array(read(OUT / "protocol.json")["split"])
    observed = target(split, 4)
    result = {}
    for b in BUDGETS:
        selected = np.zeros_like(z, bool)
        for fold in range(4):
            mask = split == fold
            reg = read(OUT / f"reg-{fold}.json")
            scores = benefit.predict_gain(
                torch.from_numpy(x[mask]), torch.from_numpy(z[mask]), reg["reg"]
            ).numpy()
            selected[mask] = scores > reg["thresholds"][str(b)]
        same_species = 0.0
        random = 0.0
        for i, row in enumerate(selected):
            random += row.sum() * observed[i].mean()
            for species in (0, 1):
                group = z[i] == species
                same_species += row[group].sum() * observed[i, group].mean()
        row = {
            "raw_gain": float(observed[selected].mean()),
            "random_expectation": float(random / selected.sum()),
            "species_matched_expectation": float(same_species / selected.sum()),
        }
        for kind, name in enumerate(["Mg", "Cl"]):
            group = z == kind
            row[name] = {
                "share": float(selected[group].mean()),
                "mean_gain": float(observed[group].mean()),
                "selected_gain": float(observed[group & selected].mean())
                if (group & selected).any()
                else None,
            }
        result[str(b)] = row
        print(b, row)
    write(OUT / "diagnosis.json", result)


if __name__ == "__main__":
    run()
