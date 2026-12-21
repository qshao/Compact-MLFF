"""Independently verify logs from the supplemental LAMMPS comparisons."""

import sys

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .cells import REPEATS
from .plan import OUT


def verify_logs(folder, result, n, steps):
    data = []
    checks = []
    for block, end in zip(result["blocks"], range(100, steps + 1, 100), strict=True):
        path = folder / f"thermo-{end}.log"
        if block["end"] != end or sha256(path) != block["thermo"]:
            raise ValueError("Changed log")
        rows = np.array(
            [
                list(map(float, line.split()))
                for line in path.read_text().splitlines()
                if len(line.split()) == 5 and line.split()[0].isdigit()
            ]
        )
        np.testing.assert_array_equal(rows[:, 0], np.arange(end - 100, end + 1))
        np.testing.assert_allclose(
            rows[:, 2] + rows[:, 3], rows[:, 4], atol=1e-7, rtol=0
        )
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite thermo")
        if data:
            np.testing.assert_allclose(rows[0], data[-1], atol=1e-5, rtol=0)
            data.extend(rows[1:])
        else:
            data.extend(rows)
        checks.append(block["peak"])
    v = np.asarray(data)
    delta = 1000 * (v[:, -1] - v[0, -1]) / (3 * n)
    np.testing.assert_allclose(max(checks), abs(delta).max(), atol=1e-7, rtol=0)
    minimum = min(r.get("min_A", r.get("minimum")) for r in result["blocks"])
    ms = sum(r["seconds"] for r in result["blocks"]) * 1000 / steps
    if "ms_step" in result:
        np.testing.assert_allclose(result["ms_step"], ms, atol=1e-8, rtol=0)
    return {
        "steps": steps,
        "peak": float(abs(delta).max()),
        "last": float(delta[-1]),
        "min_A": minimum,
        "temperature": float(v[:, 1].mean()),
        "ms": ms,
        "sha": sha256(folder / "result.json"),
    }


def run(tag):
    base = OUT / "scaling" / tag / "2000steps"
    record = {}
    for n in list(REPEATS)[1:]:
        folder = base / "mpa32" / str(n)
        m = read(folder / "result.json")
        reference = read(base / "mpa" / str(n) / "identity.json")
        for field in (
            "gpu",
            "input",
            "model",
            "torch",
            "steps",
            "size",
            "geometry",
            "engine",
        ):
            if m["identity"][field] != reference[field]:
                raise ValueError("Changed conditions")
        a = verify_logs(folder, m, n, 2000)
        a["numerical_pass"] = m["numerical_pass"]
        folder = OUT / "native" / tag / str(n)
        native = read(folder / "result.json")
        if native["input"] != reference["input"]:
            raise ValueError("Different input")
        b = verify_logs(folder, native, n, 4000)
        for flag, key in enumerate(("python", "native")):
            rows = [r for r in native["blocks"] if r["native"] == bool(flag)]
            if len(rows) != 20 or any(
                (r["end"] // 100 - 1) % 4 in (1, 2) for r in rows if not flag
            ):
                raise ValueError("Unbalanced ABBA")
            np.testing.assert_allclose(
                native["metrics"][key]["ms_step"],
                sum(r["seconds"] for r in rows) / 2,
                rtol=0,
                atol=1e-8,
            )
        b.update(speedup=native["speedup"], faster=native["faster_blocks"])
        record[str(n)] = {"mpa32": a, "native": b}
        print(n, a["ms"], a["numerical_pass"], b["speedup"], b["faster"])
    folder = OUT / "extended" / tag
    d = read(folder / "result.json")
    if d["identity"]["input"] != read(base / "hybrid/1024/identity.json")["input"]:
        raise ValueError("Different long trajectory input")
    extended = verify_logs(folder, d, 1024, 20000)
    print("Extended", extended)
    write(
        OUT / "supplement.json",
        {"sizes": record, "extended": extended, "code": sha256(__file__)},
    )


if __name__ == "__main__":
    run(sys.argv[1])
