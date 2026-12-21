"""Pair P1 cases with fresh controls. Incomplete runs never qualify a setting."""

import sys
import time
from collections import defaultdict

import numpy as np

from .threads import HERE, OUT, TRAIN, delta, read, schedule, sha256, write


def summary(rows):
    ratio = np.array([r["speedup"] for r in rows])
    t = [r["elapsed"] for r in rows]
    return {
        "pairs": len(rows),
        "matches": sum(r["pass"] for r in rows),
        "median_speedup": float(np.median(ratio)),
        "throughput_ratio": sum(r["control"] for r in rows) / sum(t),
        "median_seconds": float(np.median(t)),
        "p95_seconds": float(np.percentile(t, 95)),
        "max_sampled_MiB": max(r["memory"] for r in rows),
        "extra_attempts": sum(r["extra_attempts"] for r in rows),
        "eligible_for_confirmation": len(rows) == 12
        and all(r["pass"] and not r["extra_attempts"] for r in rows)
        and sum(t) < sum(r["control"] for r in rows),
    }


def report():
    plan = read(OUT / "plan.json")
    if plan["threads_source"] != sha256(HERE / "threads.py") or plan["order"] != [
        list(row) for row in schedule()
    ]:
        raise ValueError("Benchmark changed")
    done = {}
    for key, rep, t in schedule():
        folder = OUT / key / str(rep) / str(t)
        if not (folder / "complete.json").exists():
            continue
        rec = read(folder / "complete.json")
        r = read(folder / "result.json", rec["result"])
        read(folder / "audit.json", rec["audit"])
        if r["threads"] != t or not rec["seconds"] > 0:
            raise ValueError("Invalid timing")
        for file, digest in r["files"].items():
            if sha256(folder / file) != digest:
                raise ValueError("Run changed")
        original = read(
            TRAIN / "qe" / key / "result.json",
            plan["sources"][key]["receipt"]["result"],
        )
        if not delta(r, original)["pass"]:
            raise ValueError("Historical parity failure")
        done[key, rep, t] = (r, rec["seconds"], len(list(folder.glob("attempt-*"))) - 1)
    rows = defaultdict(list)
    for (key, rep, t), (r, elapsed, retries) in done.items():
        if (key, rep, 2) not in done:
            continue
        control, seconds, extra = done[key, rep, 2]
        rows[key.split("-")[0] + "-" + str(t)].append(
            {
                "id": key,
                "rep": rep,
                "control": seconds,
                "elapsed": elapsed,
                "speedup": seconds / elapsed,
                "memory": r["peak_sampled_MiB"],
                "extra_attempts": retries + (extra if t != 2 else 0),
                "iterations": r["scf_iterations"],
                "timers": r["seconds"],
                **delta(r, control),
            }
        )
    result = {
        "plan": sha256(OUT / "plan.json"),
        "completed": len(done),
        "summary": {k: summary(v) for k, v in rows.items()},
        "rows": dict(rows),
    }
    finished = len(done) == len(plan["order"])
    write(
        OUT / ("report.json" if finished else "progress.json"),
        result,
        replace=not finished,
    )
    print("Audited", len(done), "of", len(plan["order"]), result["summary"], flush=True)
    return finished


if __name__ == "__main__":
    for _ in range(144 if "--follow" in sys.argv else 1):
        if report() or "--follow" not in sys.argv:
            break
        time.sleep(300)
