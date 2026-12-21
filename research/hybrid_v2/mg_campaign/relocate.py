"""Resume a sampling shard on a different leased GPU after stopping its old unit."""

import subprocess
import sys

import torch
from salt_common import MPA, MPA_HASH, lease

from compact_mlff.study.storage import read, sha256, write

from . import sample
from .sample import MD, OUT, liquid, mixtures


def run(gpu, shard):
    from mace.calculators import MACECalculator

    active = subprocess.check_output(
        [
            "systemctl",
            "--user",
            "show",
            f"mgcamp-sample-{shard}",
            "-p",
            "ActiveState",
            "--value",
        ],
        text=True,
    ).strip()
    if gpu == shard or active not in ("inactive", "failed"):
        raise ValueError("Original shard still active")
    sample.setup()
    checks = read(OUT / "checks.json")
    p = read(OUT / "freeze.json", checks["freeze"])
    if (
        checks["sampler"] != sha256(sample.__file__)
        or not checks["passed"]
        or sha256(MPA) != MPA_HASH
        or any(sha256(OUT / "fits" / k / "4.json") != h for k, h in p["models"].items())
    ):
        raise ValueError("Changed sampling protocol")
    seeds = read(OUT / "training.json", p["training"])["seeds"][shard::2]
    mat = next(m for m in sample.MATERIALS if m.name == "mgcl2")
    if mat.temperature != 1150:
        raise ValueError("Temperature")
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        model = MACECalculator(
            model_paths=str(MPA),
            device="cuda",
            default_dtype="float32",
            enable_cueq=True,
        )
        for seed in seeds:
            receipt = MD / f"{seed}.json"
            folder = liquid.TRIAL / mat.name / str(seed)
            if receipt.exists():
                continue
            print("Resuming shard", shard, "seed", seed, "GPU", gpu)
            if not mixtures.trial(mat, seed, model, gpu, 20000, False):
                raise SystemExit(75)
            result = liquid.screen(mat.name, seed)
            print("Liquid", seed, result["passed"])
            write(
                receipt,
                {
                    "screen": sha256(folder / "screen.json"),
                    "checks": sha256(OUT / "checks.json"),
                    "seed": seed,
                    "gpu": gpu,
                    "sampler": checks["sampler"],
                    "engine": sha256(mixtures.__file__),
                    "mpa": MPA_HASH,
                    "shard": shard,
                    "relocated_worker": sha256(__file__),
                },
            )


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
