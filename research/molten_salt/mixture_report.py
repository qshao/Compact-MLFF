"""LiCl–KCl short-lag motion and shell statistics across two independent melts."""

from pathlib import Path

import numpy as np

from liquid import TRIAL, trajectory
from salt_common import read, sha256, write
from stages_qe import INDEX, STUDY
from transfer_data import MIX


def measure(name, seed):
    _, a, rows, files = trajectory(name, seed)
    report = read(TRIAL / name / str(seed) / "screen.json")
    if not report["passed"] or report["source"] != files:
        raise ValueError("Changed trajectory")
    x = np.array([r["x"] for r in rows[200:]])
    x -= np.average(x, axis=1, weights=a.get_masses())[:, None, :]
    z = np.array(a.get_chemical_symbols())
    out = {}
    for s in sorted(set(z)):
        for lag in (20, 40, 80):
            d = x[lag:, z == s] - x[:-lag, z == s]
            # A²/ps = 1e-8 m²/s. Use units of 1e-9 m²/s.
            out[f"{s}_apparent_D_{lag // 20}ps"] = float(
                (d * d).sum(2).mean() * 10 / (6 * lag * 0.05)
            )
    for k in report["blocks"][0]["coordination"]:
        out[f"{k}_CN"] = float(
            np.mean([b["coordination"][k]["mean"] for b in report["blocks"]])
        )
    for k in report["blocks"][0]["rdf"]:
        b = report["blocks"][0]
        r = np.array(b["edges_A"])
        p = np.mean([b["rdf"][k] for b in report["blocks"]], axis=0).argmax()
        out[f"{k}_peak_A"] = float((r[p] + r[p + 1]) / 2)
    return out


def report():
    root = STUDY / "ms3"
    read(root / "blind/result.json")
    out = {}
    for name in (*MIX, "licl-050"):
        seeds = (
            (9608, 9708)
            if name == "licl-050"
            else (9400 + INDEX[name], 9500 + INDEX[name])
        )
        a, b = [measure(name, s) for s in seeds]
        out[name] = {
            k: {
                "mean": float((a[k] + b[k]) / 2),
                "starts": [a[k], b[k]],
                "half_range": float(abs(a[k] - b[k]) / 2),
            }
            for k in a
        }
    dest = Path(__file__).parent / "evidence"
    write(dest / "ms3-motion.json", out)
    write(dest / "ms3-blind.json", read(root / "blind/result.json"))
    write(
        root / "decision.json",
        {
            "motion": sha256(dest / "ms3-motion.json"),
            "test": sha256(root / "blind/result.json"),
            "validation": sha256(root / "validation.json"),
        },
    )
    print(out["licl-050"])


if __name__ == "__main__":
    report()
