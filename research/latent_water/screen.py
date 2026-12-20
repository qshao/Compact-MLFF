"""Geometry-only eligibility of fixed-water NVE starting configurations."""

from pathlib import Path
import numpy as np
from compact_mlff.latent.experiment import inputs
from compact_mlff.physics.water import infer_molecules
from compact_mlff.study.storage import write
from common import ROOT


def screen(frames):
    results = []
    for a in frames:
        reason = None
        try:
            infer_molecules(a)
        except ValueError as exc:
            reason = str(exc)
        results.append(
            dict(
                id=a.info["config_id"],
                reason=reason,
                force_rms=float(np.sqrt(np.mean(a.arrays["force"] ** 2))),
            )
        )
    return results


if __name__ == "__main__":
    sets, _ = inputs(ROOT / "data/normalized/water_v1", 48, 12)
    for role, frames in sets.items():
        rows = screen(frames)
        print(role, sum(row["reason"] is None for row in rows), len(rows))
        write(Path("runs") / (role + "_screen.json"), rows)
