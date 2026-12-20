"""Development comparison on identical geometries only. Training budgets differ."""

from pathlib import Path

import numpy as np
from compact_mlff.data.split import sha256
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.storage import read, write

from common import ROOT


def compare(count=12):
    manifest = ROOT / "data/normalized/water_v1"
    frames, offset = inputs(manifest, 1, count)
    frames = frames["valid"]
    keys = [a.info["config_id"] for a in frames]
    e = np.array([a.get_potential_energy() + offset * len(a) for a in frames])
    f = np.array([a.arrays["force"] for a in frames])
    archive = read(ROOT / "runs/p6/accuracy_report_002/accuracy_report.json")
    results = {}
    for stem, cid in zip(["mace", "nep", "maceles", "qnep"], ["C0", "C1", "C2", "C3"]):
        verified = next(m for m in archive["candidates"] if m["candidate_id"] == cid)
        base = ROOT / f"runs/research_{stem}_verified_001_validation"
        record = read(
            base / "evaluation.json", verified["evidence"]["evaluation_sha256"]
        )
        path = base / "predictions.npz"
        if (
            record["status"] != "PASS"
            or record["role"] != "valid"
            or record["final_holdout"]
            or record["model_sha256"] != verified["model_sha256"]
            or record["manifest_sha256"] != sha256(manifest / "dataset_manifest.json")
            or sha256(path) != verified["evidence"]["predictions_sha256"]
        ):
            raise ValueError("Unverified archive")
        with np.load(path, allow_pickle=False) as d:
            if d["ids"][:count].tolist() != keys:
                raise ValueError("Validation mismatch")
            de = d["energy_eV"][:count] - e
            df = d["forces_eV_per_A"][:count] - f
            results[stem] = dict(
                energy_meV_atom=float(1000 * np.sqrt(np.mean(de**2)) / 192),
                force_eV_A=float(np.sqrt(np.mean(df**2))),
                source=sha256(path),
                model=record["model_sha256"],
            )
    return dict(validation=keys, models=results)


if __name__ == "__main__":
    write(Path("runs/comparison.json"), compare())
