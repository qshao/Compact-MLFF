"""Read the MS8 receipt counts without opening model predictions or labels."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[3] / "runs/hybrid_v2/ms8-prospective-001"


def progress(base=BASE):
    estimates = []
    for name in ("nacl", "mgcl2"):
        times = []
        counts = defaultdict(int)
        retries = 0
        for stage in ("training", "evaluation"):
            path = base / f"{name}-{stage}.json"
            if not path.exists():
                continue
            for row in json.loads(path.read_text())["rows"]:
                path = base / "done" / (row["id"] + ".json")
                if path.exists():
                    receipt = json.loads(path.read_text())
                    if receipt["attempts"] > 1:
                        retries += 1
                    counts[row["arm"]] += 1
                    times.append(receipt["seconds"])
        print(
            f"{name}   targeted {counts['targeted']}/8   ordinary {counts['ordinary']}/8   evaluation {counts['evaluation']}/12   retried frames {retries}"
        )
        if times:
            print(
                f"  Mean successful QE time {mean(times):.1f} s over {len(times)} labels"
            )
            estimates.append(mean(times) * (28 - len(times)))
        if (base / f"{name}-results.json").exists():
            print("  Scored")
        elif (base / "fits" / name / "freeze.json").exists():
            print("  Six fits frozen")
    if len(estimates) == 2 and sum(estimates) > 0:
        print(
            f"Approximate remaining QE time {sum(estimates) / 120:.0f} min with two busy GPUs. Excludes retries and CPU analysis."
        )
    if (base / "REPORT.md").exists():
        print(base / "REPORT.md")


if __name__ == "__main__":
    progress()
