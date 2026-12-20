"""Collect independently checkable development results without any test labels."""

from pathlib import Path

import numpy as np
from compact_mlff.data.split import sha256
from compact_mlff.study.storage import read, write

from representation import Replay
from rich_fit import ARMS, EPOCHS
from rich_scale import BLOCKS, DEST, REPEATS, SIZE

OUT = Path("evidence/rich")


def verify_sources(hashes):
    for filename, digest in hashes.items():
        if sha256(filename) != digest:
            raise ValueError(f"Source changed: {filename}")


def collect(seed):
    root = Path(f"runs/rich-{seed}")
    protocol = read(root / "protocol.json")
    verify_sources(protocol["scripts"])
    cache = Path("runs/full_cache/protocol.json")
    if (
        protocol["seed"] != seed
        or protocol["cache"] != sha256(cache)
        or protocol["initial"]
        != read(Path(f"evidence/hybrid/seed-{seed}.json"))["fit.json"]["model"]
    ):
        raise ValueError("Baseline or split changed")
    ids = read(cache)["ids"]
    schedule = read(root / "replay.json")
    if schedule != Replay(ids["train"], np.asarray(schedule["scores"])).report(
        seed, EPOCHS
    ):
        raise ValueError("Sampling mismatch")
    receipts = read(root / "complete.json")
    models = {}
    for arm in ARMS:
        for filename in ("model.pt", "fit.json", "tails.json"):
            key = f"{arm}/{filename}"
            if sha256(root / key) != receipts[key]:
                raise ValueError(f"Changed {key}")
        fit = read(root / arm / "fit.json")
        tail = read(root / arm / "tails.json")
        if (
            fit["model"] != receipts[f"{arm}/model.pt"]
            or len(fit["history"]) != EPOCHS
            or [r["id"] for r in tail["frames"]] != ids["valid"]
            or not all(0 <= v < 1e-8 for v in tail["parity"])
        ):
            raise ValueError("Validation receipt mismatch")
        np.testing.assert_allclose(
            fit["frame_force_rmse"],
            [r["frame_rmse"] for r in tail["frames"]],
            rtol=1e-7,
        )
        models[arm] = {"fit": fit, "tails": tail}
        print(
            seed,
            arm,
            fit["parameters"],
            *(
                round(v, 6)
                for v in [
                    fit["energy_meV_atom"],
                    fit["force_eV_A"],
                    *[tail["atom_vector"][k] for k in ("p75", "p95", "p99", "max")],
                ]
            ),
        )
    write(
        OUT / f"seed-{seed}.json",
        {
            "models": models,
            "protocol": protocol,
            "replay": schedule,
            "hashes": receipts,
        },
    )
    return models


def scale():
    protocol = read(DEST / "protocol.json")
    verify_sources(protocol["hashes"])
    receipts = read(DEST / "complete.json")
    if protocol["records"] != read(Path("runs/rich-37123/complete.json")):
        raise ValueError("Training receipts changed")
    data = {}
    for reps in REPEATS:
        size = 64 * int(np.prod(reps))
        for arm in ("control", "rich"):
            key = f"{arm}-{size}"
            path = DEST / key / "result.json"
            row = read(path, receipts[key])
            if (
                row["atoms"] != 3 * size
                or row["model"] != protocol["records"][arm + "/model.pt"]
                or len(row["step_ms"]) != BLOCKS
                or SIZE * BLOCKS != protocol["steps"]
                or not row["checks"]
                or not np.all(np.asarray(row["checks"]) < 1e-8)
                or not np.all(np.asarray(row["step_ms"]) > 0)
            ):
                raise ValueError("Timing or parity mismatch")
            np.testing.assert_allclose(np.mean(row["step_ms"]), row["mean_ms"])
            data[key] = row
            print(
                key,
                round(row["mean_ms"], 3),
                round(np.median(row["replay_ms"]), 3),
                round(np.median(row["plain_replay_ms"] or [0]), 3),
                row["rebuilds"],
                round(row["peak_bytes"] / 2**20),
            )
    write(
        OUT / "scaling.json",
        {
            "protocol": protocol,
            "results": data,
            "hashes": receipts,
            "angular_parity": read(DEST / "parity.json"),
        },
    )


if __name__ == "__main__":
    for seed in (37123, 37124):
        collect(seed)
    scale()
