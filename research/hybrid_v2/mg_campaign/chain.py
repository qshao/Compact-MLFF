"""Restart from the last accepted disk receipt and respect the global deadline."""

import subprocess
import sys
import time

from .plan import END, OUT, SEEDS


def wait(files):
    while not all(f.exists() for f in files):
        if time.time() > END - 120:
            raise SystemExit("Campaign closed")
        time.sleep(20)


def stage(name):
    print("Entering", name, flush=True)
    subprocess.run(
        [sys.executable, "-u", "-m", f"hybrid_v2.mg_campaign.{name}"],
        check=True,
        timeout=max(1, END - time.time() - 10),
    )


def run(task):
    from compact_mlff.study.storage import read

    if task == "prepare":
        wait([OUT / "independent" / f"{seed}.json" for seed in SEEDS])
        stage("prepare")
        return
    if task not in ("training", "evaluation"):
        raise ValueError(task)
    data = read(OUT / f"{task}.json")
    wait([OUT / task / "done" / (r["id"] + ".json") for r in data["rows"]])
    if task == "training":
        if not (OUT / "freeze.json").exists():
            stage("fit")
        stage("checks")
    else:
        wait([OUT / "predicted.json"])
        stage("evaluate")


if __name__ == "__main__":
    run(sys.argv[1])
