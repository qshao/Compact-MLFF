"""Matched mixed-precision LAMMPS trajectories with the same frozen weights."""

import gc
import sys

import torch
from salt_common import lease

from compact_mlff.study.storage import read, sha256

from . import cells, coarse, engine, precision, scale
from .fit import model_path
from .plan import OUT


def run(gpu, tag, sizes, arm):
    if arm not in ("mixed", "coarse"):
        raise ValueError(arm)
    f = read(OUT / "freeze.json")
    path = model_path(f["primary"])
    source = OUT / "precision" / tag
    evidence = read(source / "results.json")
    plan = read(source / "plan.json")
    if (
        plan["code"] != sha256(precision.__file__)
        or plan["engine"] != sha256(engine.__file__)
        or plan["model"] != f["models"][f["primary"]]
        or sha256(path) != plan["model"]
    ):
        raise ValueError("Precision study mismatch")
    base = OUT / "scaling" / tag / "2000steps"
    with lease(gpu):
        for size in sizes:
            row = evidence[str(size)]["mixed"]
            reference = read(base / "hybrid" / str(size) / "result.json")
            identity = reference["identity"]
            if (
                not row["passed"]
                or not reference["passed"]
                or identity["gpu"] != gpu
                or identity["code"] != sha256(scale.__file__)
                or identity["engine"] != plan["engine"]
                or identity["model"] != sha256(path)
                or identity["geometry"] != sha256(cells.__file__)
                or identity["torch"] != str(torch.__version__)
                or identity["name"] != torch.cuda.get_device_name()
            ):
                raise ValueError("Unmatched test or missing parity")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            a = cells.initial(size)
            calc = engine.Hybrid(path, a, size)
            if arm == "coarse":
                folder = OUT / "coarse" / tag
                study = read(folder / "results.json")
                chosen = study["selected"]
                if (
                    not chosen
                    or read(folder / "plan.json")["code"] != sha256(coarse.__file__)
                    or not study["sizes"][str(size)][chosen]["passed"]
                ):
                    raise ValueError("Coarse plan mismatch")
                calc.fast = coarse.Coarse(calc, int(chosen), row["iterations"] // 2)
            else:
                calc.fast = precision.Refined(calc.fast, row["iterations"] // 2)
            meta = {
                **identity,
                "arm": arm,
                "coarse": sha256(coarse.__file__) if arm == "coarse" else None,
                "adapter": sha256(__file__),
                "precision": sha256(source / "results.json"),
                "solver": sha256(precision.__file__),
            }
            result = scale.run_cell(base / arm / str(size), a, calc, meta, 2000)
            if result["identity"]["input"] != identity["input"]:
                raise ValueError("Changed input")
            print("Result", size, arm, result["ms_step"], result["passed"], flush=True)
            del calc
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], list(map(int, sys.argv[4:])), sys.argv[3])
