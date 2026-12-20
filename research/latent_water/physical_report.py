"""Audit matched 48-frame fits on the full validation split, including rare regimes."""

from pathlib import Path

import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.storage import read, write

from capacity_tails import distribution, rows, summary
from common import ROOT
from physical_moe import REGIMES, restore
from physical_pilot import OUT
from train_study import residuals


def report():
    destination = Path("evidence/physical")
    protocol = read(OUT / "protocol.json")
    for path, digest in protocol["sources"].items():
        if sha256(path) != digest:
            raise ValueError(path)
    write(destination / "pilot.json", protocol)
    frames, offset = inputs(ROOT / "data/normalized/water_v1", 1, 158)
    frames = frames["valid"]
    valid = rows(frames)
    for key in ("physical", "uniform"):
        fit = read(OUT / key / "result.json")
        path = OUT / key / "model.pt"
        if sha256(path) != fit["model"]:
            raise ValueError(key)
        calc = restore(path)
        model = calc.model.requires_grad_(False)
        weights = []
        hook = model.energy.router.register_forward_hook(
            lambda _, args, w, weights=weights: weights.append(w.detach())
        )
        try:
            errors = [residuals(model, row, False, False) for row in valid]
        finally:
            hook.remove()
        df = torch.stack([f for _, f in errors])
        de = torch.stack([e.detach() for e, _ in errors]) + calc.offset - offset
        if abs(float(df[:12].square().mean().sqrt()) - fit["component_rmse"]) > 1e-8:
            raise ValueError("Cached labels disagree")
        result = summary(
            df.numpy(),
            1000 * de.numpy(),
            [a.info["config_id"] for a in frames],
            frames[0].get_chemical_symbols(),
        )
        groups = torch.stack(weights).argmax(-1)
        result["by_regime"] = {}
        for k, label in enumerate(REGIMES):
            subset = df[groups == k]
            result["by_regime"][label] = {
                "atoms": len(subset),
                "component_rmse": float(subset.square().mean().sqrt()),
                "vector": distribution(subset.norm(dim=-1).numpy()),
            }
        result["pilot_12"] = fit
        result["ablated_12"] = {}
        for k, label in enumerate(REGIMES):

            def mute(_, args, y):
                return torch.zeros_like(y)

            hook = model.energy.experts[k].register_forward_hook(mute)
            try:
                force = torch.stack(
                    [residuals(model, row, False, False)[1] for row in valid[:12]]
                )
            finally:
                hook.remove()
            result["ablated_12"][label] = float(force.square().mean().sqrt())
        write(destination / f"{key}.json", result)
        print(
            key,
            result["component_rmse"],
            result["energy_rmse"],
            result["frame_rmse"],
            result["atom_vector"]["max"],
        )
        print(
            "Regimes",
            [(k, v["component_rmse"]) for k, v in result["by_regime"].items()],
        )
        print("12", fit["component_rmse"], result["ablated_12"])


if __name__ == "__main__":
    report()
