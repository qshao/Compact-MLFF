"""Identify the energy terms contributing to the largest pilot vector error."""

from pathlib import Path

import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent import graph
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.storage import read, write

from common import ROOT
from physical_moe import restore
from physical_pilot import OUT


def run():
    valid = inputs(ROOT / "data/normalized/water_v1", 1, 158)[0]["valid"]
    folder = Path("evidence/physical")
    for name in ("physical", "uniform"):
        record = read(folder / f"{name}.json")
        idx = record["worst_atom_frame"]
        row = record["frames"][idx]
        a = valid[idx]
        i = row["atom_index"]
        path = OUT / name / "model.pt"
        if (
            sha256(path) != record["pilot_12"]["model"]
            or a.info["config_id"] != row["id"]
        ):
            raise ValueError("Misaligned checkpoint or frame")
        model = restore(path).model
        x, c, z, edges, _ = graph(a, model.config)
        x.requires_grad_()
        parts = model(x, c, z, edges, None)
        forces = {
            key: -torch.autograd.grad(e, x, retain_graph=True)[0][i]
            for key, e in parts.items()
        }
        reference = torch.tensor(a.arrays["force"][i])
        delta = sum(forces.values()) - reference
        if abs(float(delta.norm()) - row["max_vector"]) > 1e-7:
            raise ValueError("Direct force mismatch")
        dist = a.get_all_distances(mic=True)[i]
        near = [(int(k), a[int(k)].symbol, float(dist[k])) for k in dist.argsort()[1:6]]
        report = {
            "id": row["id"],
            "atom": i,
            "reference": reference.tolist(),
            "nearest": near,
            "terms": {k: v.tolist() for k, v in forces.items()},
            "error": delta.tolist(),
        }
        write(folder / f"{name}_outlier.json", report)
        print(name, report)


if __name__ == "__main__":
    run()
