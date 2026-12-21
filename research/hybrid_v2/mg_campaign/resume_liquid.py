"""Finish missing MACE continuations after an external GPU preemption."""

import gc
import subprocess
import sys

import torch
from salt_common import MPA_HASH, lease

from compact_mlff.study.storage import read, sha256, write

from . import liquid_probe as study
from .liquid_probe import BASE


def run(gpu):
    plan = read(BASE / "protocol.json")
    original = plan["gpu"]
    status = subprocess.check_output(
        [
            "systemctl",
            "--user",
            "show",
            f"mgcamp-liquid_probe-{original}-hybrid-mpa",
            "-p",
            "ActiveState",
            "--value",
        ],
        text=True,
    ).strip()
    if (
        status not in ("failed", "inactive")
        or plan["code"] != sha256(study.__file__)
        or plan["teacher"] != MPA_HASH
        or plan["engine"] != sha256(study.engine.__file__)
    ):
        raise ValueError("Worker still running or changed")
    config = BASE / "relocation.json"
    if not config.exists():
        write(
            config,
            {
                "previous": sha256(BASE / "protocol.json"),
                "code": sha256(__file__),
                "gpu": gpu,
                "seeds": [
                    s
                    for s in plan["seeds"]
                    if not (BASE / "mpa" / str(s) / "result.json").exists()
                ],
            },
        )
    move = read(config)
    if (
        move["code"] != sha256(__file__)
        or move["gpu"] != gpu
        or sha256(BASE / "protocol.json") != move["previous"]
    ):
        raise ValueError("Relocation mismatch")
    with lease(gpu):
        for seed in move["seeds"]:
            result = BASE / "mpa" / str(seed) / "result.json"
            if result.exists():
                continue
            result.parent.mkdir(exist_ok=True, parents=True)
            a, path = study.source(seed)
            if (
                sha256(path)
                != read(BASE / "hybrid" / str(seed) / "result.json")["input"]
            ):
                raise ValueError("Changed start")
            model = study.Teacher(a)
            report = study.integrate(gpu, "mpa", seed, model, a, path)
            write(result, {**report, "relocation": sha256(config)})
            print(seed, report["passed"], flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run(int(sys.argv[1]))
