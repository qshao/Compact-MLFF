"""Independent sampling only after locking the trained models and derivative checks."""

import sys

import liquid
import mixtures
import torch
from salt_common import MPA, MPA_HASH, ROOT, lease
from salts import MATERIALS

from compact_mlff.study.storage import read, sha256, write

# Keep the MACE environment independent of the fit-time modules.
OUT = ROOT / "runs/hybrid_v2/mg-campaign-001"
MD = OUT / "independent"


def setup():
    mixtures.TRIALS = liquid.TRIAL = MD / "md"


def run(gpu):
    from mace.calculators import MACECalculator

    setup()
    p = read(OUT / "freeze.json")
    release = read(OUT / "checks.json")
    if (
        release["freeze"] != sha256(OUT / "freeze.json")
        or release["sampler"] != sha256(__file__)
        or (not release["passed"] and not p["diagnostic"])
    ):
        raise ValueError("Prerequisites failed")
    recipe = read(OUT / "training.json", p["training"])
    if sha256(MPA) != MPA_HASH or any(
        sha256(OUT / "fits" / k / "4.json") != v for k, v in p["models"].items()
    ):
        raise ValueError("Changed weights")
    mat = next(m for m in MATERIALS if m.name == "mgcl2")
    if mat.temperature != 1150:
        raise ValueError("Temperature")
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        model = MACECalculator(
            model_paths=str(MPA),
            device="cuda",
            default_dtype="float32",
            enable_cueq=True,
        )
        for seed in recipe["seeds"][gpu::2]:
            receipt = MD / f"{seed}.json"
            folder = liquid.TRIAL / mat.name / str(seed)
            if not receipt.exists():
                print("Starting", seed, flush=True)
                if not mixtures.trial(mat, seed, model, gpu, 20000, False):
                    raise SystemExit(75)
                result = liquid.screen(mat.name, seed)
                print("Liquid", seed, result["passed"], flush=True)
                write(
                    receipt,
                    {
                        "screen": sha256(folder / "screen.json"),
                        "checks": sha256(OUT / "checks.json"),
                        "seed": seed,
                        "gpu": gpu,
                        "sampler": sha256(__file__),
                        "engine": sha256(mixtures.__file__),
                        "mpa": MPA_HASH,
                    },
                )


if __name__ == "__main__":
    run(int(sys.argv[1]))
