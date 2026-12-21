"""Longer fixed-condition NVE replay on the largest benchmark input."""

import sys

import torch
from salt_common import lease

from compact_mlff.study.storage import read, sha256

from . import cells, coarse, engine, scale
from .fit import model_path
from .plan import OUT


def run(gpu, tag):
    size = 1024
    original = read(OUT / "scaling" / tag / "2000steps/coarse/1024/result.json")
    study = read(OUT / "coarse" / tag / "results.json")
    numerics = read(OUT / "coarse" / tag / "numerics.json")
    f = read(OUT / "freeze.json")
    path = model_path(f["primary"])
    identity = original["identity"]
    if (
        not original["passed"]
        or not numerics["passed"]
        or identity["model"] != sha256(path)
        or identity["coarse"] != sha256(coarse.__file__)
        or identity["engine"] != sha256(engine.__file__)
        or identity["code"] != sha256(scale.__file__)
    ):
        raise ValueError("Missing prior tests")
    with lease(gpu):
        a = cells.initial(size)
        calc = engine.Hybrid(path, a, size)
        grid = study["selected"]
        calc.fast = coarse.Coarse(
            calc, int(grid), study["sizes"][str(size)][grid]["iterations"]
        )
        info = {
            **identity,
            "gpu": gpu,
            "name": torch.cuda.get_device_name(),
            "steps": 20000,
            "adapter": sha256(__file__),
        }
        result = scale.run_cell(OUT / "extended" / tag, a, calc, info, 20000)
        if result["identity"]["input"] != identity["input"]:
            raise ValueError("Changed initial state")
        print(
            result["steps"], result["peak_meV_atom"], result["min_A"], result["passed"]
        )


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
