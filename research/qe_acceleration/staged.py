"""Successive elimination using immutable trials from the original GPU study."""

import os
import subprocess
import sys
from pathlib import Path

from .solver_inputs import EXTRA, IO, OUT, P2, P3, cases, plan
from .solvers import choose, phase
from .threads import CASES, sha256, write


def shortlist(stats):
    winners = [k for k in choose(stats) if "+" not in k]
    compute = [k for k in winners if k not in IO]
    storage = [k for k in winners if k in IO]
    if not compute:
        return storage
    best = max(compute, key=lambda k: stats[k]["throughput"])
    return compute + [best + "+" + k for k in storage]


def finalist(stats):
    fast = [k for k, v in stats.items() if v["eligible"]]
    compact = [k for k, v in stats.items() if v["storage_eligible"]]
    if not fast and not compact:
        return []

    def speed(k):
        return stats[k]["throughput"]

    best = max(fast or compact, key=speed)
    small = [
        k for k in compact if speed(k) >= 0.98 * speed(best) and (not fast or k in fast)
    ]
    return [max(small, key=speed) if small else best]


def select(stage, summary, policy):
    choices = {salt: policy(stats) for salt, stats in summary.items()}
    write(
        OUT / stage / "selection.json",
        {
            "candidates": choices,
            "report": sha256(OUT / stage / "report.json"),
            "policy": sha256(OUT / "staged.json"),
        },
    )
    print(stage, "selected", choices, flush=True)
    return choices


def run():
    data = cases()
    manifest = plan(data)
    options = {salt: [*IO, *P3, *P2] for salt in ("nacl", "mgcl2")}
    if "--check" in sys.argv:
        import json

        assert json.loads((OUT / "plan.json").read_text()) == manifest
        print("Verified staged inputs and original manifest")
        return
    device = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "1",
            "--query-gpu=name,uuid,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if device != manifest["device"] or os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("Device changed")
    write(OUT / "plan.json", manifest)
    write(
        OUT / "staged.json",
        {
            "plan": sha256(OUT / "plan.json"),
            "policy": sha256(Path(__file__)),
            "screen": CASES[:2],
            "challenge": CASES[2:4],
            "confirmation": EXTRA,
            "repeats": 3,
        },
    )
    screen = phase(data, "screen", CASES[:2], options, 1)
    candidates = select("screen", screen, shortlist)
    challenge = phase(data, "challenge", CASES[2:4], candidates, 1)
    finalists = select("challenge", challenge, finalist)
    confirmed = phase(data, "confirmation", EXTRA, finalists, 3)
    print("Staged benchmark finished", confirmed, flush=True)


if __name__ == "__main__":
    run()
