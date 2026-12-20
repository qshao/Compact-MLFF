"""Evaluate model errors by training-derived severity and compare paired seeds."""

from pathlib import Path
from statistics import mean

import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.storage import read, write

from capacity_scope import scope
from capacity_tails import rows
from common import ROOT
from force_loss import force_loss
from hybrid import restore
from train_study import residuals

DEST = Path("evidence/hybrid")
GROUPS = ("hybrid", "tail", "geometry")


def evaluate(path, valid):
    model = restore(path).model.requires_grad_(False)
    force = [residuals(model, row, False, False)[1].detach() for row in valid]
    return {
        "component_rmse": float(torch.stack(force).square().mean().sqrt()),
        "top10_rmse": float(
            torch.stack([force_loss(f, 1.0, 0.05) for f in force]).mean().sqrt()
        ),
        "frame_top10_rmse": [float(force_loss(f, 1.0, 0.05).sqrt()) for f in force],
    }


def severity(frames):
    return np.array(
        [
            np.sqrt(np.mean(np.sort(np.sum(a.arrays["force"] ** 2, axis=1))[-10:]))
            for a in frames
        ]
    )


def analyze(name, seed, valid, ids, high, threshold):
    key = f"{name}-{seed}"
    base = Path("runs") / key
    hashes = read(base / "complete.json")
    records = {p: read(base / p, h) for p, h in hashes.items()}
    protocol = records["protocol.json"]
    if (
        protocol["epochs"] != 24
        or protocol["seed"] != seed
        or protocol["cache"] != sha256("runs/full_cache/protocol.json")
    ):
        raise ValueError("Incorrect training split, duration or seed")
    if name == "hybrid" and protocol.get("tail_weight", 0) != 0:
        raise ValueError("Control mismatch")
    if name != "hybrid" and (protocol["tail_weight"], protocol["tail_fraction"]) != (
        0.1,
        0.05,
    ):
        raise ValueError("Unexpected tail loss")
    if bool(protocol.get("geometry")) != (name == "geometry"):
        raise ValueError("Wrong sampling schedule")
    if name == "geometry":
        schedule = records["curriculum.json"]
        if (
            not np.isclose(threshold, schedule["threshold"])
            or sum(schedule["visits"]) != 24 * 1270
        ):
            raise ValueError("Invalid schedule")
        for path, digest in protocol["scripts"].items():
            if sha256(path) != digest:
                raise ValueError(path)
    model = base / "model.pt"
    if sha256(model) != records["fit.json"]["model"]:
        raise ValueError(key)
    d = records["tails.json"]
    if [r["id"] for r in d["frames"]] != ids:
        raise ValueError("Frame mismatch")
    output = DEST / f"objective-{key}.json"
    if output.exists():
        prior = read(output)
        if prior["hashes"] != hashes:
            raise ValueError("Stale predictions")
        metrics = prior["worst_ten"]
    else:
        metrics = evaluate(model, valid)
    if abs(metrics["component_rmse"] - d["component_rmse"]) > 1e-8:
        raise ValueError("Prediction disagreement")
    stats = {
        "energy": d["energy_rmse"],
        "force": d["component_rmse"],
        "top10": metrics["top10_rmse"],
        "p75_frame": d["frame_rmse"]["p75"],
        "p95_frame": d["frame_rmse"]["p95"],
        "worst_frame": d["frame_rmse"]["max"],
        "p99_vector": d["atom_vector"]["p99"],
        "max_vector": d["atom_vector"]["max"],
    }
    for label, mask in [("high", high), ("other", ~high)]:
        for suffix, x in [
            ("rmse", d["frames"]),
            ("top10", metrics["frame_top10_rmse"]),
        ]:
            v = (
                np.array([a["frame_rmse"] for a in x])
                if suffix == "rmse"
                else np.array(x)
            )
            stats[label + "_" + suffix] = float(np.sqrt(np.mean(v[mask] ** 2)))
    if name != "hybrid":
        records["scope"] = scope(read("evidence/capacity/geometry.json"), d["frames"])
        write(DEST / f"{key}.json", records)
    write(output, {"hashes": hashes, "stats": stats, "worst_ten": metrics})
    print(key, stats, flush=True)
    return stats


def run():
    frames = inputs(ROOT / "data/normalized/water_v1", 1270, 158)[0]
    threshold = float(np.percentile(severity(frames["train"]), 75))
    high = severity(frames["valid"]) >= threshold
    ids = [a.info["config_id"] for a in frames["valid"]]
    valid = rows(frames["valid"])
    result = {"threshold": threshold, "high_ids": [k for k, m in zip(ids, high, strict=True) if m]}
    for name in GROUPS:
        pair = []
        for seed in (37123, 37124):
            if (Path(f"runs/{name}-{seed}") / "complete.json").exists():
                pair.append(analyze(name, seed, valid, ids, high, threshold))
        if len(pair) == 2:
            result[name] = {k: mean(row[k] for row in pair) for k in pair[0]}
            print(name, result[name], flush=True)
    if all(n in result for n in GROUPS):
        write(DEST / "comparison.json", result)


if __name__ == "__main__":
    run()
