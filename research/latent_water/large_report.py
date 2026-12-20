"""Archive the two matched 3,072-atom energy and force timing trials."""

from pathlib import Path

import numpy as np
from compact_mlff.data.split import sha256
from compact_mlff.study.storage import read, write


def collect(root=Path("runs/largecompare")):
    protocol = read(root / "protocol.json")
    if protocol["script"] != sha256("replay_bench.py") or protocol["repeat"] != [
        4,
        2,
        2,
    ]:
        raise ValueError("Invalid protocol")
    for path, digest in protocol["dependencies"].items():
        if sha256(path) != digest:
            raise ValueError("Timing dependency changed")
    records = {}
    ids = None
    models = {
        "hybrid": read(Path("evidence/hybrid/seed-37123.json"))["fit.json"]["model"],
        "mace": read(Path("evidence/capacity/archives.json"))["models"]["mace"][
            "model"
        ],
    }
    for name in ("hybrid", "mace", "cueq"):
        rows = [read(root / f"{name}-{idx}.json") for idx in (0, 7)]
        for row in rows:
            if row["atoms"] != 3072 or row["model"] != models.get(name, models["mace"]):
                raise ValueError("Size or model mismatch")
            for key in ("reference_error", "moved_error", "reset_error"):
                if len(row[key]) != 2 or not all(0 <= v < 1e-7 for v in row[key]):
                    raise ValueError("Parity failure")
        keys = [r["id"] for r in rows]
        if len(set(keys)) != 2 or (ids is not None and ids != keys):
            raise ValueError("Unmatched frames")
        ids = keys
        means = {}
        for metric in ("eager_ms", "replay_ms"):
            batches = np.asarray([r[metric] for r in rows])
            if batches.shape != (2, 5) or not np.all(batches > 0):
                raise ValueError("Incomplete benchmark")
            means[metric] = float(np.median(batches, axis=1).mean())
        records[name] = {"rows": rows, "mean_of_medians": means}
        print(name, means, [r["edges"] for r in rows])
    write(Path("evidence/rich/large.json"), {"protocol": protocol, "models": records})


if __name__ == "__main__":
    collect()
