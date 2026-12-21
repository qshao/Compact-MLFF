"""Check model and trajectory hashes and summarize unseen force scans."""

from pathlib import Path

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .design import OUT, radial

HERE = Path(__file__).parent / "evidence"


def verify(folder):
    replay = read(folder / "verify.json")
    for kind in ("control", "joint", "trim"):
        root = folder / kind
        results = read(root / "results.json")
        for mode in radial.WIDTH:
            record = results[mode]
            bundle = read(root / f"model-{mode}.json", record["model"])
            if min(bundle["radial"]) < 0 or len(bundle["radial"]) != radial.WIDTH[mode]:
                raise ValueError("Radial weights")
            for k, r in enumerate(record["folds"]):
                read(root / f"fold-{k}-{mode}.json", r["model"])
            values = np.array(replay["predictions"][f"{kind}-{mode}"])
            if values.shape != (16, 289) or not np.isfinite(values).all():
                raise ValueError("GPU predictions")
            if kind == "joint":
                read(root / f"nve-{mode}.json", replay["paths"][mode]["hash"])
    scan = read(folder / "joint/scan.json")
    out = {}
    for mode in radial.WIDTH:
        out[mode] = {}
        for pair in ("MgMg", "MgCl", "ClCl"):
            records = [x for x in scan if x["mode"] == mode and x["pair"] == pair]
            forces = np.array([x["forces"] for x in records])
            if (
                len({x["parent"] for x in records}) != 13
                or forces.shape != (13, 14)
                or not np.isfinite(forces).all()
            ):
                raise ValueError("Incomplete scan")
            v = forces[:, :8]
            change = np.diff(v, axis=1)
            out[mode][pair] = {
                "minimum": float(v.min()),
                "nonmonotone": int((change.max(1) > 0).sum()),
                "max_rise": float(change.max()),
            }
    return out


def package():
    files = ["design", "complete", "joint", "verify", "timing"]
    for kind in ("joint", "trim", "control"):
        files.append(kind + "/results")
        for m in radial.WIDTH:
            files.append(f"{kind}/model-{m}")
            files.extend(f"{kind}/fold-{k}-{m}" for k in range(4))
    files.extend(
        [
            "control/plan",
            "joint/scan",
            "joint/scan-plan",
            *[f"joint/nve-{m}" for m in radial.WIDTH],
        ]
    )
    for name in files:
        write(HERE / (name + ".json"), read(OUT / (name + ".json")))
    write(HERE / "summary.json", verify(HERE))
    write(
        HERE / "manifest.json",
        {
            str(p.relative_to(HERE)): sha256(p)
            for p in sorted(HERE.rglob("*.json"))
            if p.name != "manifest.json"
        },
    )


if __name__ == "__main__":
    package()
