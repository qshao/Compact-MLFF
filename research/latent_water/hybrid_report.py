"""Verify training, accuracy, tail, dynamics and paired CUDA timing evidence."""

import argparse
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.study.storage import read, write

from capacity_scope import scope
from hybrid import restore
from train_study import dataset, residuals

OUT = Path("evidence/hybrid")
MODELS = ("mace", "cueq", "moe", "l", "hybrid")


def audit(path):
    model = restore(path).model.requires_grad_(False)
    rows = dataset(Path("runs/responses"), "cpu")[0]["valid"]
    features = []

    def observe(_, args):
        features.append(args[0].detach())

    def errors():
        f = torch.stack(
            [residuals(model, row, False, False)[1].detach() for row in rows]
        )
        return float(f.square().mean().sqrt())

    hook = model.energy.register_forward_pre_hook(observe)
    try:
        base = errors()
    finally:
        hook.remove()
    x = torch.cat(features)
    prior = model.energy.router(x[:, 88:])
    logits = model.energy.logits(x[:, :88])
    w = (0.9 * prior + 0.025) * (1.5 * logits.tanh()).exp()
    w = w / w.sum(1, keepdim=True)
    result = {
        "base": base,
        "mean": w.mean(0).tolist(),
        "top": torch.bincount(w.argmax(1), minlength=4).tolist(),
    }

    def mute(_, args, y):
        return torch.zeros_like(y)

    for name, module in [
        ("prior_only", model.energy.logits),
        *[(f"mute_{k}", m) for k, m in enumerate(model.energy.experts)],
    ]:
        handle = module.register_forward_hook(mute)
        try:
            result[name] = errors()
        finally:
            handle.remove()
    return result


def collect(gpu):
    seed = 37123 + gpu
    base = Path(f"runs/hybrid-{seed}")
    checks = read(base / "complete.json")
    records = {k: read(base / k, v) for k, v in checks.items()}
    training = records["protocol.json"]
    fit = records["fit.json"]
    if sha256(base / "model.pt") != fit["model"] or training["seed"] != seed:
        raise ValueError("Changed fit")
    cache = read("runs/full_cache/protocol.json", training["cache"])
    data = records["tails.json"]
    if cache["ids"]["valid"] != [r["id"] for r in data["frames"]]:
        raise ValueError("Validation membership mismatch")
    records["scope"] = scope(read("evidence/capacity/geometry.json"), data["frames"])
    dest = OUT / f"routing-{seed}.json"
    if not dest.exists():
        write(dest, audit(base / "model.pt"))
    records["routing"] = read(dest)
    folder = Path(f"runs/matches{gpu}")
    protocol = read(folder / "protocol.json")
    for mapping in (training["scripts"], protocol["dependencies"]):
        for file, digest in mapping.items():
            if sha256(file) != digest:
                raise ValueError(file)
    if (
        protocol["script"] != sha256("replay_bench.py")
        or protocol["uuid"] != training["uuid"]
        or protocol["seed"] != seed
    ):
        raise ValueError("Changed benchmark")
    old = read("evidence/capacity/outcomes.json")
    mace = read("evidence/capacity/archives.json")["models"]["mace"]["model"]
    models = {
        "mace": mace,
        "cueq": mace,
        "hybrid": fit["model"],
        **{n: old[f"{n}-{seed}"]["fit"]["model"] for n in ("l", "moe")},
    }
    timing = {}
    for name in MODELS:
        timing[name] = []
        for idx in (0, 7):
            row = read(folder / f"{name}-{idx}.json")
            if row["id"] != cache["ids"]["valid"][idx] or row["model"] != models[name]:
                raise ValueError(name)
            for key in ("eager_ms", "replay_ms"):
                values = row[key]
                if len(values) != 5 or not all(
                    np.isfinite(x) and x > 0 for x in values
                ):
                    raise ValueError(key)
            for key in ("reference_error", "moved_error", "reset_error"):
                if not all(0 <= x < 1e-7 for x in row[key]):
                    raise ValueError(key)
            timing[name].append(row)
    records.update(timing=timing, benchmark=protocol, hashes=checks)
    write(OUT / f"seed-{seed}.json", records)
    return records


def summarize(records):
    table = {}
    for name in MODELS:
        rows = [row for record in records for row in record["timing"][name]]
        table[name] = {
            key: mean(median(r[key]) for r in rows) for key in ("eager_ms", "replay_ms")
        }
        table[name]["max_parity_error"] = max(
            max(r[k])
            for r in rows
            for k in ("reference_error", "moved_error", "reset_error")
        )
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--saved",
        action="store_true",
        help="Summarize archived seed records without loading checkpoints",
    )
    args = parser.parse_args()
    if args.saved:
        results = [read(OUT / f"seed-{seed}.json") for seed in (37123, 37124)]
    else:
        results = [collect(gpu) for gpu in range(2)]
    table = summarize(results)
    write(OUT / "timing.json", table)
    print(table)
    for r in results:
        d = r["tails.json"]
        print(
            d["component_rmse"],
            d["energy_rmse"],
            d["frame_rmse"],
            d["atom_vector"]["max"],
            r["routing"],
        )
        for k in (0, 7):
            t = r[f"md-{k}/result.json"]
            print(
                t["steps"], t["failure"], t["steps"] / t["seconds"], t["samples"][-1:]
            )
