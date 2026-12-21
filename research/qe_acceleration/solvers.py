"""Paired P2/P3 screen followed by separate-melt confirmation."""

import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

from .solver_inputs import EXTRA, IO, OPTIONS, OUT, P2, P3, cases, plan
from .solver_run import trial
from .threads import CASES, delta, sha256, write


def order(names, index):
    names = list(names)
    pos = index % len(names)
    return names[pos:] + names[:pos]


def pair(key, rep, arm, r, c):
    row = {
        "case": key,
        "repeat": rep,
        "arm": arm,
        "control_scratch_bytes": c["scratch_bytes"],
        "control_wfc_bytes": c["wfc_bytes"],
        "control_timers": c["timers"],
        "control_s": c["elapsed"],
        "control_iterations": c["iterations"],
    }
    if r is None:
        return {**row, "pass": False, "failed": True}
    parity = delta(r, c)
    return {
        **row,
        "scratch_bytes": r["scratch_bytes"],
        "wfc_bytes": r["wfc_bytes"],
        "elapsed_s": r["elapsed"],
        "speedup": c["elapsed"] / r["elapsed"],
        "iterations": r["iterations"],
        "timers": r["timers"],
        "memory": r["memory"],
        "paired": parity,
        "historical": r["historical"],
        "pass": parity["pass"]
        and r["historical"]["pass"]
        and r["attempts"] == c["attempts"] == 1,
    }


def summarize(rows, expected):
    ok = [r for r in rows if r["pass"]]
    stats = {
        "runs": len(rows),
        "accepted": len(ok),
        "eligible": False,
        "storage_eligible": False,
    }
    if ok:
        elapsed = [r["elapsed_s"] for r in ok]
        ratio = sum(r["control_s"] for r in ok) / sum(elapsed)
        wins = sum(r["speedup"] > 1 for r in ok)
        saved = 1 - sum(r["scratch_bytes"] for r in ok) / sum(
            r["control_scratch_bytes"] for r in ok
        )
        stats.update(
            scratch_fraction_saved=saved,
            storage_eligible=len(rows) == len(ok) == expected
            and saved >= 0.5
            and ratio >= 0.98
            and all(r["arm"].split("+")[-1] in IO and r["wfc_bytes"] == 0 for r in ok),
            throughput=ratio,
            median_ratio=float(np.median([r["speedup"] for r in ok])),
            median_seconds=float(np.median(elapsed)),
            p95_seconds=float(np.percentile(elapsed, 95)),
            peak_MiB=max(r["memory"] for r in ok),
            wins=wins,
            eligible=len(rows) == len(ok) == expected
            and ratio >= 1.05
            and wins * 2 > expected,
        )
    return stats


def choose(summary):
    winners = []
    for family in (P2, P3):
        good = [k for k in family if summary[k]["eligible"]]
        if good:
            winners.append(max(good, key=lambda k: summary[k]["throughput"]))
    storage = [k for k in IO if k in summary and summary[k]["storage_eligible"]]
    if storage:
        winners.append(max(storage, key=lambda k: summary[k]["scratch_fraction_saved"]))
    if len(winners) >= 2:
        winners.append("+".join(winners))
    return winners


def phase(data, stage, keys, options, repeats):
    records = defaultdict(list)
    for rep in range(repeats):
        for key in keys:
            salt = key.split("-")[0]
            names = options[salt]
            if not names:
                continue
            idx = [k for k in keys if k.startswith(salt + "-")].index(key)
            sequence = order(
                ["control", *names], idx * 2 + rep if stage == "screen" else idx + rep
            )
            results = {k: trial(data, stage, key, rep, k) for k in sequence}
            for arm in names:
                rec = pair(key, rep, arm, results[arm], results["control"])
                records[salt, arm].append(rec)
                print(stage, key, rep, arm, rec["pass"], rec.get("speedup"), flush=True)
            write(
                OUT / stage / "progress.json",
                {"rows": {"/".join(k): v for k, v in records.items()}},
                replace=True,
            )
    summary = {
        s: {
            k: summarize(
                records[s, k], repeats * sum(name.startswith(s + "-") for name in keys)
            )
            for k in opts
        }
        for s, opts in options.items()
    }
    write(
        OUT / stage / "report.json",
        {
            "plan": sha256(OUT / "plan.json"),
            "rows": {"/".join(k): v for k, v in records.items()},
            "summary": summary,
        },
    )
    return summary


def run():
    data = cases()
    manifest = plan(data)
    if "--check" in sys.argv:
        print("Verified", len(data), "cases and", len(OPTIONS), "screen settings")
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
    options = {s: list(IO) + list(P3) + list(P2) for s in ("nacl", "mgcl2")}
    screen = phase(data, "screen", CASES, options, 1)
    selected = {s: choose(v) for s, v in screen.items()}
    write(
        OUT / "selection.json",
        {"candidates": selected, "screen": sha256(OUT / "screen/report.json")},
    )
    confirmed = phase(data, "confirmation", EXTRA, selected, 3)
    print("P2/P3 finished", confirmed, flush=True)


if __name__ == "__main__":
    run()
