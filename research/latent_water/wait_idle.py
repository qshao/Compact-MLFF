"""Wait for a free device before starting a worker with its own GPU lease."""

import os
import subprocess
import sys
import time
from pathlib import Path


def busy(own_pid=None):
    pids = set(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                index,
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            text=True,
        ).split()
    )

    return bool(pids - {str(own_pid)})


if __name__ == "__main__":
    index = os.environ["CUDA_VISIBLE_DEVICES"]
    after = os.environ.get("WATER_AFTER")
    if after:
        receipt = Path("runs") / after
        if receipt.suffix != ".json":
            receipt = receipt / "complete.json"
        print("Waiting for", receipt, flush=True)
        while not receipt.is_file():
            time.sleep(30)
    if sys.argv[1] == "capacity_study.py":
        print("Waiting for full response cache", time.ctime())
        for _ in range(360):
            if Path("runs/full_cache/valid-157.json").is_file():
                break
            time.sleep(10)
        else:
            raise TimeoutError("Response cache did not complete")
    if sys.argv[1] == "replay_bench.py" and "hybrid" in sys.argv[4:]:
        while not Path(f"runs/hybrid-{int(sys.argv[3])}/complete.json").is_file():
            time.sleep(30)
    if index not in ("0", "1"):
        raise ValueError("Expected one GPU index")
    args = [sys.executable, "-u", *sys.argv[1:]]
    while True:
        print("Queued for GPU", index, time.ctime())
        while True:
            if not busy():
                time.sleep(10)
                if not busy():
                    break
            time.sleep(60)
        print("Starting on GPU", index, time.ctime())
        if sys.argv[1] not in (
            "capacity_study.py",
            "hybrid_fit.py",
            "repeat_fit.py",
            "rich_fit.py",
            "rich_scale.py",
            "matched_md.py",
            "replay_bench.py",
        ):
            os.execv(sys.executable, args)
        with subprocess.Popen(args) as worker:
            while True:
                try:
                    code = worker.wait(timeout=10)
                    if code == 75:
                        break
                    sys.exit(code)
                except subprocess.TimeoutExpired:
                    if busy(worker.pid):
                        print("Yielding GPU to another process", time.ctime())
                        worker.terminate()
                        worker.wait()
                        break
