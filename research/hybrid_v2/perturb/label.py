"""Use MS8 audited receipts in an isolated directory with a shared GPU queue."""

import os
import sys
import time

from campaign import claim
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from ..ms8 import label
from . import plan
from .plan import OUT


def run(gpu):
    if os.environ["CUDA_VISIBLE_DEVICES"] != str(gpu):
        raise ValueError("Device")
    label.BASE = OUT
    cfg = label.recipe("mgcl2")
    p = read(OUT / "plan.json")
    if p["code"] != sha256(plan.__file__) or len(p["rows"]) != 16:
        raise ValueError("Plan")
    write(
        OUT / "freeze.json",
        {
            "code": sha256(__file__),
            "plan": sha256(OUT / "plan.json"),
            "qe": sha256(OUT / "mgcl2-qe.json"),
        },
    )
    while True:
        pending = [
            r for r in p["rows"] if not (OUT / "done" / (r["id"] + ".json")).exists()
        ]
        if not pending:
            break
        with lease(gpu):
            for r in pending[:: 1 if gpu == 0 else -1]:
                with claim(OUT / "locks" / r["id"]) as owner:
                    if owner and not (OUT / "done" / (r["id"] + ".json")).exists():
                        label.run_one(gpu, "mgcl2", r, cfg)
                        break
            else:
                time.sleep(10)
    print("All labels accepted")


if __name__ == "__main__":
    run(int(sys.argv[1]))
