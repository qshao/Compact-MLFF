"""Verify the compared models, shared-grid replay and all excluded contact paths."""

from pathlib import Path

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .fit import MODES, OUT

HERE = Path(__file__).parent / "evidence"


def summary(folder):
    fits = read(folder / "results.json")
    replay = read(folder / "verify.json")
    timing = read(folder / "timing.json")
    scans = read(folder / "scan.json")
    result = {}
    for mode in MODES:
        b = fits[mode]
        read(folder / f"model-{mode}.json", b["model"])
        for i, fold in enumerate(b["folds"]):
            read(folder / f"fold-{i}-{mode}.json", fold["model"])
        t = timing["models"][mode]
        if t["model"] != b["model"] or max(t["delta"]) > 1e-7:
            raise ValueError("Timing mismatch")
        v = np.array(replay["predictions"][mode])
        if v.shape != (16, 289) or not np.isfinite(v).all():
            raise ValueError("Missing replay")
        if mode in replay["paths"]:
            read(folder / f"nve-{mode}.json", replay["paths"][mode]["hash"])
        pairs = {}
        for pair in ("MgMg", "ClCl", "MgCl"):
            rows = [r for r in scans if r["mode"] == mode and r["pair"] == pair]
            f = np.stack([r["forces"] for r in rows])
            if (
                len({r["parent"] for r in rows}) != 13
                or f.shape != (13, 14)
                or not np.isfinite(f).all()
            ):
                raise ValueError("Invalid path")
            f = f[:, :8]
            pairs[pair] = {
                "reversals": int((np.diff(f, axis=1).max(1) > 0).sum()),
                "minimum": float(f.min()),
                "maximum": float(f.max()),
            }
        result[mode] = {
            "scan": pairs,
            "contact_misses": sum(x["misses"] for x in b["folds"]),
            "speedup": t["speedup"],
        }
    return result


if __name__ == "__main__":
    for p in OUT.glob("*.json"):
        if p.name.startswith("scan-") and p.name != "scan-plan.json":
            continue
        write(HERE / p.name, read(p))
    write(HERE / "summary.json", summary(HERE))
    write(
        HERE / "manifest.json",
        {
            p.name: sha256(p)
            for p in sorted(HERE.glob("*.json"))
            if p.name != "manifest.json"
        },
    )
