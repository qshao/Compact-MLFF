"""Persistently dispatch disjoint screened research batches after the NaCl services."""

import subprocess
import sys
import time

from campaign import claim
from pipeline import task
from salt_common import read, write
from stages_qe import STUDY
from transfer_data import ENDPOINTS, MIX


def wait(paths, hours):
    stop = time.time() + 3600 * hours
    while time.time() < stop:
        for path in paths:
            if (path.parent / "rejected.json").exists():
                raise ValueError("Rejected " + str(path))
            if path.exists() and not read(path).get("passed", True):
                raise ValueError("Rejected " + str(path))
        if all(p.is_file() for p in paths):
            return
        time.sleep(60)
    raise TimeoutError("Missing prerequisites")


def gate(name):
    return STUDY / name / "convergence/decision.json"


def batches(gpu, names):
    jobs = [(n, r) for r in ("train", "validation") for n in names]
    for name, role in jobs:
        path = STUDY / name / role
        with claim(path / "task.lock") as mine:
            if mine and not (path / "dataset.json").exists():
                task(gpu, "transfer_data", role, name)
    wait([STUDY / n / r / "dataset.json" for n, r in jobs], 6)


def solvent_probe(gpu):
    for name in ("reline", "emim-bf4", "emim-tfsi", "bmim-bf4"):
        p = STUDY / name / "probe.json"
        if p.exists():
            continue
        try:
            task(gpu, "solvent", 500, name, mace=True)
        except subprocess.CalledProcessError as e:
            write(p, {"passed": False, "status": e.returncode})
        else:
            write(p, {"passed": True})


def run(gpu):
    wait([gate("licl-100" if gpu == 0 else "licl-000")], 5)
    if gpu == 0:
        solvent_probe(gpu)
    if gpu == 0 and not gate("licl-000").exists():
        with claim(STUDY / "mgcl2/pilot.lock") as mine:
            if mine and not gate("mgcl2").exists():
                task(gpu, "stages_qe", "mgcl2")
    wait([gate(n) for n in ENDPOINTS], 5)
    batches(gpu, MIX)
    if gpu == 1:
        task(gpu, "mixture_fit")
        if not gate("mgcl2").exists():
            with claim(STUDY / "mgcl2/pilot.lock") as mine:
                if mine:
                    task(gpu, "stages_qe", "mgcl2")
    else:
        wait([STUDY / "ms3/validation.json"], 2)
        task(gpu, "blind_mixture", "sample", mace=True)
        task(gpu, "blind_mixture", "score", mace=True)
    wait([gate("mgcl2")], 5)
    batches(gpu, ["mgcl2"])
    if gpu == 0:
        task(gpu, "mg_response")
        task(gpu, "mg_dynamics")


if __name__ == "__main__":
    run(int(sys.argv[1]))
