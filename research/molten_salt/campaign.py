"""Two independent label workers with exclusive claims and immutable selections."""

import fcntl
import sys
import time
from contextlib import contextmanager

import numpy as np

from pilot import FOLDER, IDS
from reference import BASE, point
from salt_common import OUT, deadline, lease, read, sha256, start, write
from selection import candidates, frame, select, validation


@contextmanager
def claim(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def path_for(key):
    return FOLDER / key / "base" if key in IDS else OUT / "labels" / key


def ready(key):
    return (path_for(key) / "result.json").is_file()


def wait_for(path):
    while not path.is_file():
        if time.time() > deadline() - 1800:
            raise TimeoutError("Deadline")
        time.sleep(30)
    return read(path)


def validated(key, row):
    if not ready(key):
        raise ValueError(key)
    return point(frame(row), path_for(key), BASE)


def plan(train, valid):
    file = OUT / "round1.json"
    if not file.exists():
        with claim(OUT / "plan.lock") as locked:
            if locked and not file.exists():
                slow = max(validated(k, train[k])["elapsed"] for k in IDS)
                remaining = max(0, deadline() - time.time() - 1800)
                cap = min(48, 2 + int(0.8 * remaining * 2 / slow))
                if cap < 12:
                    raise RuntimeError("Feasibility only")
                nv = round(cap / 6)
                n = round(0.6 * (cap - nv))
                write(
                    file,
                    {
                        "cap": cap,
                        "pilot_max_seconds": slow,
                        "train": select(train, n, IDS),
                        "validation": validation(valid, nv),
                    },
                )
    return wait_for(file)


def work(gpu, keys, rows, estimate):
    while True:
        outstanding = [k for k in keys if not ready(k)]
        if not outstanding:
            return
        if (OUT / "pause.json").exists():
            raise RuntimeError("Paused after reference failure")
        if time.time() + estimate > deadline() - 1800:
            raise TimeoutError("Insufficient time")
        for key in outstanding:
            folder = path_for(key)
            with claim(folder / "claim.lock") as locked:
                if not locked or ready(key):
                    continue
                for trial in range(2):
                    try:
                        with lease(gpu):
                            if time.time() + estimate > deadline() - 1800:
                                raise TimeoutError("End of window")
                            r = point(frame(rows[key]), folder, BASE)
                        estimate = max(estimate, r["elapsed"])
                        break
                    except Exception as e:
                        write(
                            folder / f"error-{time.time_ns()}.json", {"failure": str(e)}
                        )
                        if trial or isinstance(
                            e, (AssertionError, ValueError, TimeoutError)
                        ):
                            write(
                                OUT / "pause.json",
                                {"key": key, "failure": str(e)},
                                replace=True,
                            )
                            raise
                break
        else:
            time.sleep(15)


def run(gpu):
    start()
    gate = wait_for(FOLDER / "decision.json")
    if not gate["passed"] or gate["recipe"] != list(BASE):
        raise ValueError("DFT gate failed")
    for seed in range(7401, 7405):
        wait_for(OUT / "md" / str(seed) / "complete.json")
    train, valid = candidates()
    first = plan(train, valid)
    estimate = 1.25 * first["pilot_max_seconds"]
    work(gpu, first["train"], train, estimate)
    errors = {}
    for k in first["train"]:
        record = validated(k, train[k])
        estimate = max(estimate, 1.25 * record["elapsed"])
        df = np.asarray(train[k]["F"]) - record["forces"]
        errors[k] = float(np.linalg.norm(df, axis=1).max())
    keys = select(
        train, first["cap"] - len(first["validation"]), first["train"], errors
    )
    write(
        OUT / "round2.json",
        {"train": keys, "residuals": errors, "validation": first["validation"]},
    )
    work(gpu, first["validation"] + keys, {**train, **valid}, estimate)
    write(
        OUT / "labels_complete.json",
        {k: sha256(path_for(k) / "result.json") for k in keys + first["validation"]},
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
