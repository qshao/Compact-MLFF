"""Replay the matched per-step thermodynamics independently of the native callback."""

import sys

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .cells import REPEATS
from .plan import OUT


def audit(folder, size):
    result = read(folder / "result.json")
    identity = read(folder / "identity.json")
    if (
        identity != result["identity"]
        or identity["size"] != size
        or identity["input"] != sha256(folder / "input.data")
        or result["steps"] != 2000
        or not result["passed"]
        or sha256(folder / "restart-2000") != result["restart"]
    ):
        raise ValueError("Unverified run")
    value = []
    counts = 0
    for block, end in zip(result["blocks"], range(100, 2001, 100), strict=True):
        path = folder / f"thermo-{end}.log"
        if end != block["end"] or sha256(path) != block["thermo"]:
            raise ValueError("Changed thermo")
        rows = [
            list(map(float, l.split()))
            for l in path.read_text().splitlines()
            if len(l.split()) == 5 and l.split()[0].isdigit()
        ]
        v = np.array(rows)
        np.testing.assert_array_equal(v[:, 0], np.arange(end - 100, end + 1))
        np.testing.assert_allclose(v[:, 2] + v[:, 3], v[:, 4], atol=1e-7, rtol=0)
        if value:
            np.testing.assert_allclose(v[0], value[-1], atol=1e-5, rtol=0)
            value.extend(v[1:])
        else:
            value.extend(v)
        if block["min_A"] < 1.4 or (
            block["residual"] is not None and block["residual"] > 1e-9
        ):
            raise ValueError("Unsafe trajectory")
        counts += block["rebuilds"]
    v = np.array(value)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite thermo")
    np.testing.assert_array_equal(v[:, 0], np.arange(2001))
    delta = (v[:, -1] - v[0, -1]) * 1000 / (3 * size)
    np.testing.assert_allclose(
        abs(delta).max(), result["peak_meV_atom"], rtol=0, atol=1e-7
    )
    times = np.array([r["seconds"] for r in result["blocks"]]) * 10
    np.testing.assert_allclose(times.mean(), result["ms_step"], atol=1e-8, rtol=0)
    return {
        "identity": identity,
        "sha": sha256(folder / "result.json"),
        "ms_step": result["ms_step"],
        "ns_day": result["ns_day"],
        "block_median_ms": float(np.median(times)),
        "p95_block_ms": float(np.percentile(times, 95)),
        "rebuilds": counts,
        "gpu_GiB": result["gpu_GiB"],
        "peak_meV_atom": result["peak_meV_atom"],
        "min_A": result["min_A"],
        "last_meV_atom": float(delta[-1]),
        "mean_K": float(v[:, 1].mean()),
        "max_vector": max(v[1] for v in result["checks"]),
    }


def run(tag):
    base = OUT / "scaling" / tag / "2000steps"
    results = {}
    for size in REPEATS:
        if size == 32:
            continue
        row = {
            arm: audit(base / arm / str(size), size)
            for arm in ("hybrid", "mixed", "coarse", "mpa")
        }
        a, b = row["hybrid"], row["mpa"]
        for field in (
            "size",
            "gpu",
            "input",
            "name",
            "code",
            "engine",
            "torch",
            "steps",
            "geometry",
            "freeze",
        ):
            if len({item["identity"][field] for item in row.values()}) != 1:
                raise ValueError(("Unmatched pair", field))
        row["speedup"] = {
            arm: b["ms_step"] / entry["ms_step"] for arm, entry in row.items()
        }
        results[str(size)] = row
        print(size, a["ms_step"], b["ms_step"], row["speedup"])
    write(base / "audit.json", {"code": sha256(__file__), "results": results})


if __name__ == "__main__":
    run(sys.argv[1])
