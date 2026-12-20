"""Matched eager force timing, excluding neighbor list and setup in both cases."""

from pathlib import Path

import numpy as np
from compact_mlff.data.split import sha256
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.storage import write

from archived_comparison import compare
from capacity_study import timed
from common import ROOT


def benchmark(dev, out: Path | None = None):
    from mace.calculators import MACECalculator

    record = compare(158)["models"]["mace"]
    path = ROOT / "runs/research_mace_selected_001/water_validation_selected.model"
    if sha256(path) != record["model"]:
        raise ValueError("MACE checkpoint mismatch")
    calc = MACECalculator(
        model_paths=str(path), device=dev, default_dtype="float64", compute_stress=False
    )
    a = inputs(ROOT / "data/normalized/water_v1", 1, 1)[0]["valid"][0]
    batch = calc._atoms_to_batch(a).to_dict()
    model = calc.models[0].eval().requires_grad_(False)

    def step():
        return model(dict(batch), training=False, compute_stress=False)["forces"]

    with np.load(
        ROOT / "runs/research_mace_verified_001_validation/predictions.npz"
    ) as data:
        expected = data["forces_eV_per_A"][0]
    for _ in range(2):
        delta = float(np.max(np.abs(step().detach().cpu().numpy() - expected)))
        if not delta < 1e-7:
            raise ValueError(delta)
    print("MACE verified", dev, delta, flush=True)
    if dev == "cuda":
        write(
            out / "mace.json",
            {
                "force_difference": delta,
                "model": record["model"],
                "direct_ms": timed(step),
                "source": sha256(__file__),
            },
        )


if __name__ == "__main__":
    benchmark("cpu")
