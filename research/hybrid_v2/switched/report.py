"""Summarize the signed scans and verify the packaged development artifacts."""

from pathlib import Path

import numpy as np

from compact_mlff.study.storage import read, sha256, write

MODES = ("guarded", "short", "adaptive", "dense")
PAIRS = ("MgMg", "MgCl", "ClCl")


def diagnostics(rows):
    """Evaluate monotonicity only in the compressed 1.45–1.80 Å region."""
    if not rows or len({r["parent"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate parent")
    forces = []
    perturbations = []
    for record in rows:
        grid = record["rows"]
        np.testing.assert_allclose([v["r"] for v in grid], 1.45 + 0.05 * np.arange(14))
        forces.append([v["force"] for v in grid])
        perturbations.append([v["environment"] for v in grid if "environment" in v])
    changes = np.asarray(perturbations)
    f = np.asarray(forces)
    if (
        changes.shape != (len(rows), 4, 2, 2)
        or not np.isfinite(changes).all()
        or not np.isfinite(f).all()
    ):
        raise ValueError("Invalid scan")
    compressed = f[:, :8]
    delta = np.diff(compressed, axis=1)
    worst, index = np.unravel_index(delta.argmax(), delta.shape)
    return {
        "parents": len(rows),
        "minimum_force": float(compressed.min()),
        "maximum_force": float(compressed.max()),
        "nonmonotone_parents": int(np.any(delta > 0, axis=1).sum()),
        "largest_rise": float(delta.max()),
        "largest_rise_parent": rows[worst]["parent"],
        "largest_rise_from_A": round(1.45 + 0.05 * index, 2),
        "max_abs_slope": float(abs(delta).max() / 0.05),
        "max_neighbor_energy_change": float(abs(changes[..., 0]).max()),
        "max_neighbor_force_change": float(abs(changes[..., 1]).max()),
    }


def summarize(folder):
    result = {}
    for key, name, n in [
        ("baseline", "scan.json", 4),
        ("ordered", "ordered/scan.json", 4),
        ("all_melts", "ordered/expanded.json", 13),
    ]:
        data = read(folder / name)
        parents = {r["parent"] for r in data}
        if len(parents) != n or len(data) != len(MODES) * len(PAIRS) * n:
            raise ValueError("Incomplete scan")
        result[key] = {}
        for mode in MODES:
            result[key][mode] = {}
            for pair in PAIRS:
                rows = [r for r in data if (r["mode"], r["pair"]) == (mode, pair)]
                if len(rows) != n:
                    raise ValueError("Missing series")
                result[key][mode][pair] = diagnostics(rows)
    return result


def verify(folder):
    for directory in (folder, folder / "ordered"):
        record = read(directory / "results.json")
        if directory == folder:
            record = record["models"]
        for name in MODES:
            r = record[name]
            read(directory / f"model-{name}.json", r["model"])
            for k, fold in enumerate(r["folds"]):
                read(directory / f"fold-{k}-{name}.json", fold["model"])
    paths = read(folder / "dynamics.json")
    for mode, row in paths.items():
        read(folder / f"md-{mode}.json", row["trajectory"])
    ordered = read(folder / "ordered/dynamics.json")
    for row in ordered:
        read(folder / "ordered" / f"md-{row['mode']}-{row['dt']}.json", row["path"])
    if set(paths) != {*MODES, "compression"} or {
        (r["mode"], r["dt"]) for r in ordered
    } != {(m, d) for m in MODES for d in (0.5, 1.0)}:
        raise ValueError("Missing trajectory")
    return summarize(folder)


if __name__ == "__main__":
    folder = Path(__file__).parent / "evidence"
    write(folder / "summary.json", verify(folder))
    write(
        folder / "manifest.json",
        {
            str(p.relative_to(folder)): sha256(p)
            for p in sorted(folder.rglob("*.json"))
            if p != folder / "manifest.json"
        },
    )
