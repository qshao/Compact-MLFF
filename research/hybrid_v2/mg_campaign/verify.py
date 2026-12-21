"""Freeze independent FP64 GPU predictions without reading any evaluation labels."""

import sys
import time

import numpy as np
import torch
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from ..revisit import model
from .fit import model_path
from .plan import OUT, atoms


def run(gpu):
    dataset = read(OUT / "evaluation.json")
    frozen = read(OUT / "freeze.json", dataset["freeze"])
    rows = dataset["rows"]
    root = OUT / "predictions"
    identity = {
        "evaluation": sha256(OUT / "evaluation.json"),
        "gpu": gpu,
        "code": sha256(__file__),
        "model": sha256(model.__file__),
        "solver": sha256(model.shared_ewald.__file__),
    }
    write(root / "identity.json", identity)
    records = {}
    with lease(gpu):
        for key, h in frozen["models"].items():
            path = model_path(key)
            if sha256(path) != h:
                raise ValueError("Changed bundle")
            report = root / f"{key}.json"
            if not report.exists():
                calc = model.ModularHybrid(path, "cuda", True)
                predictions = []
                timings = []
                for r in rows:
                    a = atoms(r)
                    a.info.clear()
                    a.calc = calc
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    y = np.r_[a.get_potential_energy(), a.get_forces().ravel()]
                    torch.cuda.synchronize()
                    timings.append(1000 * (time.perf_counter() - start))
                    predictions.append(y.tolist())
                write(
                    report,
                    {
                        "values": predictions,
                        "model": h,
                        "ms": timings,
                        "evaluation": identity["evaluation"],
                    },
                )
                print(key, "median ms", np.median(timings))
            records[key] = sha256(report)
    write(
        OUT / "predicted.json",
        {"records": records, "identity": sha256(root / "identity.json")},
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
