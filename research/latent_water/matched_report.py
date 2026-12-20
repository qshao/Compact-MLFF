"""Validate full MD receipts and generate the comparison without GPU access."""

import argparse
from pathlib import Path

import numpy as np
from compact_mlff.data.split import sha256
from compact_mlff.study.storage import read, write

OUT = Path("evidence/matched_md")
NAMES = ("hybrid", "mace", "cueq")


def validate(row, size, arm):
    if (
        row["arm"] != arm
        or row["atoms"] != 3 * size
        or row["steps"] != 2000
        or row["rebuilds"] < 1
        or row["peak_bytes"] <= 0
    ):
        raise ValueError("Invalid case")
    checks = np.asarray(row["checks"])
    if checks.shape != (3, 3) or not np.all((checks >= 0) & (checks < 1e-8)):
        raise ValueError("Parity failure")
    times = np.asarray(row["block_seconds"])
    drift = np.asarray(row["delta_meV_atom"])
    temp = np.asarray(row["temperature_K"])
    if (
        times.shape != (20,)
        or not np.all(times > 0)
        or drift.shape != (21,)
        or drift[0] != 0
        or temp.shape != (21,)
        or not np.all(temp > 0)
    ):
        raise ValueError("Invalid block data")
    seconds = times.sum()
    np.testing.assert_allclose(
        [row["seconds"], row["ms_step"], row["ns_day"], row["slope_meV_atom_ps"]],
        [
            seconds,
            seconds / 2,
            43.2 / seconds,
            np.polyfit(np.arange(21) * 0.025, drift, 1)[0],
        ],
        rtol=1e-10,
    )


def collect():
    records = {}
    common = None
    for size in (64, 128, 256, 512, 1024):
        folder = Path("runs/matched-md") / str(size)
        protocol = read(folder / "protocol.json")
        for p, d in protocol["sources"].items():
            if sha256(p) != d:
                raise ValueError(f"Source mismatch: {p}")
        signature = [
            protocol[k] for k in ("frame", "gpu", "models", "versions", "sources")
        ]
        if common is not None and common != signature:
            raise ValueError("Different model or software")
        common = signature
        hashes = read(folder / "complete.json")
        rows = {}
        raw = {}
        for arm in NAMES:
            row = read(folder / arm / "result.json", hashes[arm])
            validate(row, size, arm)
            if row["data"] != sha256(folder / arm / "water.data"):
                raise ValueError("Changed starting geometry")
            raw[arm] = row.pop("initial")
            rows[arm] = row
        if len({(r["data"], r["lammps"]) for r in rows.values()}) != 1:
            raise ValueError("Unmatched starts")
        diff = np.abs(np.array(raw["mace"]) - raw["cueq"])
        if len(diff) != 9 * size + 2 or not np.all(diff < 1e-7):
            raise ValueError("MACE conversion changed initial prediction")
        records[str(size)] = {
            "protocol": protocol,
            "results": rows,
            "digests": hashes,
            "conversion_max": float(diff.max()),
        }
    write(OUT / "results.json", records)
    return records


def tables(records):
    lines = [
        "| Waters | Model | Wall s | ms/step | ns/day | Peak MiB | Drift | Max deviation |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size in sorted(records, key=int):
        group = records[size]
        for key, label in zip(NAMES, ("Hybrid", "MACE", "MACE + cuEq"), strict=True):
            r = group["results"][key]
            lines.append(
                f"| {size} | {label} | {r['seconds']:.2f} | {r['ms_step']:.3f} | {r['ns_day']:.4f} | {r['peak_bytes'] / 2**20:.0f} | {r['slope_meV_atom_ps']:+.4f} | {max(map(abs, r['delta_meV_atom'])):.4f} |"
            )
    lines += [
        "",
        "| Waters | Hybrid speedup over MACE | Over MACE + cuEq |",
        "|---:|---:|---:|",
    ]
    for size in sorted(records, key=int):
        group = records[size]
        h, m, c = [group["results"][k]["seconds"] for k in NAMES]
        lines.append(f"| {size} | {m / h:.2f}× | {c / h:.2f}× |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Use the published measurements without local run folders",
    )
    if parser.parse_args().archive:
        records = read(OUT / "results.json")
        if set(records) != {"64", "128", "256", "512", "1024"}:
            raise ValueError("Missing or unexpected system size")
        for size, group in records.items():
            for arm in NAMES:
                validate(group["results"][arm], int(size), arm)
    else:
        records = collect()
    print(tables(records))
