"""Restartable single-device continuation of the salt campaign."""

import os
import subprocess
import sys
import time
from pathlib import Path

from campaign import wait_for
from salt_common import OUT, read, sha256
from transfer_data import MIX

HERE = Path(__file__).resolve().parent
MACE = os.environ.get(
    "MACE_PYTHON", sys.executable
)


def task(gpu, script, *args, mace=False):
    print("Starting", script, args, flush=True)
    code = HERE / (script + ".py")
    cmd = [MACE if mace else sys.executable, str(code), str(gpu), *map(str, args)]
    while True:
        try:
            subprocess.run(cmd, cwd=HERE, check=True)
            break
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 75 or script not in (
                "solvent",
                "blind_mixture",
                "repeat_melt",
            ):
                raise
            print("Device became busy. Retry from checkpoint.", flush=True)
            time.sleep(90)
    print("Finished", script, args, sha256(code), flush=True)


def run(gpu):
    if gpu not in (0, 1):
        raise ValueError("Device")
    wait_for(OUT / "labels_complete.json")
    wait_for(OUT / "dataset.json")
    if gpu == 1:
        task(gpu, "stages_qe", "licl-000")
        return
    task(gpu, "audit_qe")
    records = read(OUT / "xml-audit.json")
    if len(records) != len(read(OUT / "labels_complete.json")) + 3:
        raise ValueError("Incomplete audit")
    wait_for(OUT / "ms2/validation.json")
    try:
        task(gpu, "qualify", "freeze", mace=True)
    except subprocess.CalledProcessError:
        p = OUT / "ms2/freeze.json"
        if not p.exists() or read(p)["passed"]:
            raise
        print("MS2 rejected. Skip MD and blind confirmation.")
    else:
        task(gpu, "salt_md", 64, 128, 256, 512, 1024, mace=True)
        task(gpu, "qualify", "generate", mace=True)
        task(gpu, "qualify", "score", mace=True)
    task(gpu, "repeat_melt", *MIX, "mgcl2", mace=True)
    task(gpu, "stages_qe", "licl-100")


if __name__ == "__main__":
    run(int(sys.argv[1]))
