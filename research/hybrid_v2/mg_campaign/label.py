"""Exclusive workers for predeclared training and fresh validation geometries."""

import os
import sys
import time

from campaign import claim
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from ..ms8 import label
from . import plan
from .plan import END, OUT


def run(gpu, stage):
    if os.environ["CUDA_VISIBLE_DEVICES"] != str(gpu) or stage not in (
        "training",
        "evaluation",
    ):
        raise ValueError("Worker")
    root = OUT / stage
    label.BASE = root
    cfg = label.recipe("mgcl2")
    path = OUT / f"{stage}.json"
    data = read(path)
    if stage == "training":
        if data["source"] != sha256(plan.__file__) or len(data["rows"]) != 16:
            raise ValueError("Changed plan")
    elif data["freeze"] != sha256(OUT / "freeze.json") or len(data["rows"]) != 24:
        raise ValueError("Evaluation freeze")
    write(
        root / "identity.json",
        {
            "code": sha256(__file__),
            "input": sha256(path),
            "qe": sha256(root / "mgcl2-qe.json"),
        },
    )
    while time.time() < END - 1900:
        pending = [
            r
            for r in data["rows"]
            if not (root / "done" / (r["id"] + ".json")).exists()
        ]
        if not pending:
            print("All labels accepted")
            return
        with lease(gpu):
            if time.time() >= END - 1900:
                return
            for r in pending[:: 1 if gpu == 0 else -1]:
                with claim(root / "locks" / r["id"]) as owner:
                    if owner and not (root / "done" / (r["id"] + ".json")).exists():
                        label.run_one(gpu, "mgcl2", r, cfg)
                        break
            else:
                time.sleep(20)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
