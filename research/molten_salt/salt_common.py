"""Shared inputs and leases for local salt campaigns."""

import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from ase.build import bulk
from compact_mlff.data.split import sha256 as sha256  # noqa: PLC0414
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/molten_salt/nacl-001"
MPA = ROOT / "vendor/mace/mace/calculators/foundations_models/mace-mpa-0-medium.model"
MPA_HASH = "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"
BRANCHES = {
    7401: (1150, 1.0),
    7402: (1350, 0.95),
    7403: (1250, 1.05),
    7404: (1150, 1.0),
}
L = (32 * 58.44 / 0.602214076 / 1.515) ** (1 / 3)


def crystal():
    return bulk("NaCl", "rocksalt", a=L / 2, cubic=True).repeat((2, 2, 2))


def others(gpu):
    pids = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    ).split()
    return set(pids) - {str(os.getpid())}


@contextmanager
def lease(gpu):
    with device(gpu):
        while others(gpu):
            print("Waiting for idle GPU", gpu, flush=True)
            time.sleep(60)
        yield


def deadline():
    return read(OUT / "window.json")["end"]


def start():
    path = OUT / "window.json"
    if not path.exists():
        now = time.time()
        write(path, {"start": now, "end": now + 8 * 3600})
    if deadline() <= time.time():
        raise TimeoutError("MS1 window closed")
