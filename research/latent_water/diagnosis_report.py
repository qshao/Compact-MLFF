"""Coverage, repeatability and response to a controlled training intervention."""

from pathlib import Path

import numpy as np
from compact_mlff.data.split import sha256
from compact_mlff.study.storage import read, write
from scipy.spatial.distance import cdist

from common import ROOT
from diagnosis import MODES, OUT


def nearest(train, query):
    # Small chunks bound memory even for 162,560 training hydrogens.
    out = []
    for start in range(0, len(query), 32):
        out.append(cdist(query[start : start + 32], train).min(1))
    return np.concatenate(out)


def controls(error, force, z, count):
    hard = np.argsort(error)[-count:]
    available = error < np.percentile(error, 95)
    paired = []
    for idx in hard[::-1]:
        ids = np.flatnonzero(available & (z == z[idx]))
        nearest_id = ids[np.argmin(np.abs(force[ids] - force[idx]))]
        paired.append(nearest_id)
        available[nearest_id] = False
    return hard[::-1], np.array(paired)


def coverage():
    with np.load(OUT / "valid.npz") as v, np.load(OUT / "train.npz") as t:
        ref = read("evidence/capacity/archives.json")
        if ref["validation"] != v["ids"].tolist() or set(v["ids"]) & set(t["ids"]):
            raise ValueError("Unexpected validation IDs")
        z = v["species"].ravel()
        force = np.linalg.norm(v["forces"], axis=-1).ravel()
        error = np.linalg.norm(v["error"], axis=-1).ravel()
        count = int(np.ceil(0.01 * len(error)))
        hard, paired = controls(error, force, z, count)

        def compare(x):
            return {
                "hard": float(np.median(x[hard])),
                "paired": float(np.median(x[paired])),
                "hard_larger": float(np.mean(x[hard] > x[paired])),
            }

        values = {
            "n": count,
            "frames": len(np.unique(hard // 192)),
            "force": compare(force),
            "force_relative_gap_p95": float(
                np.percentile(
                    np.abs(force[hard] - force[paired]) / np.maximum(force[hard], 1e-8),
                    95,
                )
            ),
            "hybrid": compare(error),
            "overlap": {},
        }
        for name in ("radial", "latent"):
            train = t[name].reshape(len(t["species"].ravel()), -1)
            valid = v[name].reshape(len(z), -1)
            dist = np.full(len(z), np.nan)
            ids = np.concatenate([hard, paired])
            for k in (0, 1):
                idx = ids[z[ids] == k]
                if len(idx):
                    dist[idx] = nearest(train[t["species"].ravel() == k], valid[idx])
            values[name] = compare(dist)
        for key, d in ref["models"].items():
            p = ROOT / f"runs/research_{key}_verified_001_validation/predictions.npz"
            if sha256(p) != d["source"]:
                raise ValueError(key)
            with np.load(p) as archive:
                if archive["ids"].tolist() != ref["validation"]:
                    raise ValueError(key)
                diff = np.linalg.norm(
                    archive["forces_eV_per_A"] - v["forces"], axis=-1
                ).ravel()
            extreme = np.argsort(diff)[-count:]
            values["overlap"][key] = {
                **compare(diff),
                "common": len(np.intersect1d(hard, extreme)),
                "lower_error_fraction": float(np.mean(diff[hard] < error[hard])),
            }
        values["atoms"] = [
            {
                "id": str(v["ids"][a // 192]),
                "index": int(a % 192),
                "species": "OH"[1 - z[a]],
                "error": float(error[a]),
                "reference": float(force[a]),
            }
            for a in hard
        ]
        return values


def run():
    evidence = Path("evidence/hybrid")
    data = {
        "source": sha256(__file__),
        "protocol": read(OUT / "protocol.json"),
        "before": read(OUT / "before.json"),
    }
    if data["protocol"]["source"] != sha256("diagnosis.py"):
        raise ValueError("Changed intervention")
    for mode in MODES:
        d = read(OUT / f"{mode}.json")
        if len(d["fit_indices"]) != 128 or not all(
            0 <= i < 1270 for i in d["fit_indices"]
        ):
            raise ValueError(mode)
        data[mode] = d
    data["coverage"] = coverage()
    write(evidence / "diagnosis.json", data)
    print({k: v for k, v in data["coverage"].items() if k != "atoms"})
    for mode in ("before", *MODES):
        print(mode, data[mode]["metrics"])


if __name__ == "__main__":
    run()
