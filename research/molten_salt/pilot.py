"""Converge NaCl reference parameters on two training liquids."""

import sys
import time

import numpy as np

from reference import BASE, HIGH, point
from salt_common import OUT, deadline, lease, read, start, write
from selection import frame, pool

IDS = ("7401-15000", "7403-15000")
FOLDER = OUT / "pilot"


def difference(lo, hi):
    d = np.asarray(hi["forces"]) - np.asarray(lo["forces"])
    return {
        "rms": float(np.sqrt(np.mean(d**2))),
        "max_vector": float(np.linalg.norm(d, axis=-1).max()),
        "energy_shift": 1000 * (hi["energy"] - lo["energy"]) / len(d),
    }


def accurate(d):
    return d["rms"] <= 0.01 and d["max_vector"] <= 0.05


def report():
    changes = {}
    for key in IDS:
        changes[key] = difference(
            *[read(FOLDER / key / name / "result.json") for name in ("base", "tight")]
        )
    delta = abs(changes[IDS[0]]["energy_shift"] - changes[IDS[1]]["energy_shift"])
    kdiff = difference(
        *[read(FOLDER / IDS[0] / name / "result.json") for name in ("base", "mesh")]
    )
    passed = all(accurate(d) for d in [*changes.values(), kdiff]) and delta <= 2
    return {
        "cutoffs": changes,
        "relative_meV_atom": delta,
        "mesh": kdiff,
        "passed": passed,
        "recipe": list(BASE) if passed else None,
    }


def run(which):
    plan = {
        "nominal": [
            (IDS[0], "base", BASE),
            (IDS[0], "tight", HIGH),
            (IDS[0], "mesh", (*BASE[:2], 2)),
        ],
        "compressed": [(IDS[1], "base", BASE), (IDS[1], "tight", HIGH)],
    }
    for key, name, spec in plan[which]:
        seed = int(key[:4])
        row = pool(seed)[key]
        point(frame(row), FOLDER / key / name, spec)
    write(FOLDER / f"{which}.json", {"done": True})
    if all((FOLDER / f"{w}.json").exists() for w in plan):
        result = report()
        write(FOLDER / "decision.json", result)
        print(result)


if __name__ == "__main__":
    start()
    target = sys.argv[2]
    while not (
        OUT / "md" / ("7401" if target == "nominal" else "7403") / "complete.json"
    ).is_file():
        if time.time() > deadline() - 1800:
            raise TimeoutError("No liquid")
        time.sleep(20)
    with lease(int(sys.argv[1])):
        run(target)
