"""Exercise the salt callback on a training geometry before any fitting."""

import sys
import time

import torch

from ion_model import Ionic
from salt_common import OUT, lease, write
from salt_md import Teacher, measure
from selection import frame, pool

if __name__ == "__main__":
    a = frame(pool(7401)["7401-15000"])
    root = OUT / f"callback-smoke-{time.time_ns()}"
    with lease(int(sys.argv[1])), torch.cuda.stream(torch.cuda.Stream()):
        for label in ("formal", "dispersion", "mpa"):
            model = Teacher(a) if label == "mpa" else Ionic().cuda()
            if label != "mpa":
                model.mode = label
                if label == "dispersion":
                    model.response = 0.025
                    model.c6.fill_(4.0)
            result = measure(root / label, a, model, 10, dt=0.1)
            write(root / label / "result.json", result)
            print(label, result["checks"])
