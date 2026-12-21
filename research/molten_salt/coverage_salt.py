"""Independent training-pool coverage diagnostic for MS1."""

import os
import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from salt_common import MPA, MPA_HASH, OUT, read, sha256, write
from selection import candidates, describe, fingerprint, frame

CACHE = OUT / "embeddings"


def embed():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from mace.calculators import MACECalculator

    if sha256(MPA) != MPA_HASH:
        raise ValueError("Teacher changed")
    calc = MACECalculator(model_paths=str(MPA), device="cpu", default_dtype="float32")
    train, _ = candidates()
    for n, (key, r) in enumerate(sorted(train.items())):
        p = CACHE / (key + ".json")
        if p.exists():
            if read(p)["id"] != fingerprint(r):
                raise ValueError(key)
            continue
        a = frame(r)
        x = calc.get_descriptors(a, invariants_only=True).reshape(len(a), -1)
        summary = []
        for z in (11, 17):
            y = x[a.numbers == z]
            summary.extend([y.mean(0), *np.quantile(y, [0.05, 0.95], axis=0)])
        write(
            p,
            {
                "id": fingerprint(r),
                "checkpoint": MPA_HASH,
                "features": np.concatenate(summary).tolist(),
            },
        )
        if n % 50 == 0:
            print(n, key)


def nearest(x, idx, lower):
    x = (x - x.mean(0)) / np.maximum(x.std(0), lower)
    return cdist(x, x[idx]).min(1) / np.sqrt(x.shape[1])


def report():
    train, _ = candidates()
    keys = sorted(train)
    geom = np.stack([describe(train[k]) for k in keys])
    feats = []
    for k in keys:
        row = read(CACHE / (k + ".json"))
        if row["id"] != fingerprint(train[k]) or row["checkpoint"] != MPA_HASH:
            raise ValueError(k)
        feats.append(row["features"])
    out = {}
    for name in ["round1", "round2"]:
        picked = read(OUT / (name + ".json"))["train"]
        idx = [keys.index(k) for k in picked]
        a = nearest(geom, idx, 0.02)
        b = nearest(np.array(feats), idx, 1e-5)
        left = ~np.isin(keys, picked)
        out[name] = {
            "train": len(idx),
            "distortions": sum(k.endswith("-d") for k in picked),
            "geometry_p50_p95_max": np.percentile(a[left], [50, 95, 100]).tolist(),
            "embedding_p50_p95_max": np.percentile(b[left], [50, 95, 100]).tolist(),
            "rank_correlation": float(spearmanr(a[left], b[left]).statistic),
            "largest_embedding_gaps": [keys[i] for i in np.argsort(-b)[:10]],
        }
    write(OUT / "coverage.json", out)
    print(out)


if __name__ == "__main__":
    if sys.argv[-1] == "embed":
        embed()
    else:
        report()
