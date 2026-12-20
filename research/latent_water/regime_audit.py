"""Check the geometry-only router, independently of training or reference labels."""

from pathlib import Path

import numpy as np
import torch
from ase.neighborlist import neighbor_list
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.storage import write

from common import ROOT
from physical_moe import REGIMES, PhysicalRouter, WaterRegimes


def run():
    frames = inputs(ROOT / "data/normalized/water_v1", 1, 158)[0]["valid"]
    weights = []
    for a in frames:
        i, j, r = neighbor_list("ijd", a, 2.61)
        z = torch.tensor(a.numbers == 8, dtype=torch.long)
        features = WaterRegimes()(z, torch.tensor(i), torch.tensor(j), torch.tensor(r))
        weights.append(PhysicalRouter()(features).numpy())
    w = np.array(weights)
    if not np.allclose(w.sum(-1), 1) or w.min() < 0:
        raise ValueError("Invalid router")
    result = {"labels": list(REGIMES), "frames": len(frames)}
    oxygen = np.array([a.numbers == 8 for a in frames])
    for role, mask in (("oxygen", oxygen), ("hydrogen", ~oxygen)):
        rows = w[mask]
        result[role] = {
            "mean": rows.mean(0).tolist(),
            "top": np.bincount(rows.argmax(1), minlength=4).tolist(),
            "atoms": len(rows),
        }
    write(Path("evidence/physical/router.json"), result)
    print(result)


if __name__ == "__main__":
    run()
