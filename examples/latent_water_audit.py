"""Verify experiment receipts, calculate a validation frontier and compare kernels."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import harmonic_mean, median

import torch

from compact_mlff.data.split import sha256
from compact_mlff.latent import LatentWater, graph
from compact_mlff.latent.experiment import inputs, load_calculator
from compact_mlff.study.storage import read, write


def compare(calc, atoms):
    # Swap only the dispersion kernel. No parameter fitting or offset change.
    results = {}
    for method in ["ewald", "pme", "finite"]:
        model = LatentWater(replace(calc.model.config, solver=method))
        with torch.no_grad():
            for key, p in model.named_parameters():
                p.copy_(calc.model.get_parameter(key))
        frame = graph(atoms, model.config)
        e, f, s = model.predict(frame, component="dispersion", stress=True)
        results[method] = (e.detach(), f, s)
    e0, f0, s0 = results["ewald"]
    return dict(
        ewald_meV_atom=float(1000 * e0 / len(atoms)),
        ewald_max_force=float(f0.abs().max()),
        deviations={
            k: dict(
                meV_atom=float(1000 * (e - e0) / len(atoms)),
                max_force_eV_A=float((f - f0).abs().max()),
                max_stress_eV_A3=float((s - s0).abs().max()),
            )
            for k, (e, f, s) in results.items()
            if k != "ewald"
        },
    )


def audit(data, folder):
    protocol = read(folder / "protocol.json")
    receipts = read(folder / "complete.json")["records"]
    if set(receipts) != set(protocol["candidates"]):
        raise ValueError("Incomplete matrix")
    frames, _ = inputs(data, 1, 1)
    a = frames["valid"][0]
    if a.info["config_id"] != protocol["splits"]["valid"][0]:
        raise ValueError("Changed evaluation frame")
    scores = {}
    kernels = {}
    costs = {}
    for name, (fit_hash, bench_hash) in receipts.items():
        root = folder / name
        fit = read(root / "fit.json", fit_hash)
        if sha256(root / "model.pt") != fit["model"]:
            raise ValueError("Model mismatch")
        b = read(root / "benchmark.json", bench_hash)
        v = fit["validation"]
        speed = harmonic_mean(b["steps_s"])
        scores[name] = dict(
            **v,
            steps_s=speed,
            force_ms=median(b["cached_force_ms"]),
            edges=b["edges"],
            drift_meV_atom=b["drift_meV_atom"],
            temperature_K=b["temperature_K"],
            topology=b["topology"],
            force_fd=b["checks"][-1]["force"],
            stress_fd=b["checks"][-1]["stress"],
        )
        if b["topology"]:
            costs[name] = (v["energy_meV_atom_rmse"], v["force_eV_A_rmse"], -speed)
        if protocol["candidates"][name]["rank"]:
            kernels[name] = compare(load_calculator(root / "model.pt"), a)
    frontier = [
        k
        for k, x in costs.items()
        if not any(y != x and all(a <= b for a, b in zip(y, x)) for y in costs.values())
    ]
    return dict(
        validation_only=scores, dispersion_checks=kernels, exploratory_frontier=frontier
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    write(args.folder / "audit.json", audit(args.data, args.folder))
