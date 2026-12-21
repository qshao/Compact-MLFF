"""Fresh evaluation melts, kept outside the training and final holdout pools."""

import sys
import time

import liquid
import melt
import mixtures
import selection
import torch
from salt_common import (
    BRANCHES,
    MPA,
    MPA_HASH,
    ROOT,
    crystal,
    lease,
    sha256,
    write,
)
from salts import MATERIALS

BASE = ROOT / "runs/hybrid_v2/ms8-prospective-001"
SEEDS = {"nacl": [7801, 7802, 7803], "mgcl2": [9301, 9302, 9303]}
TIMES = (12500, 17500)


def setup():
    melt.OUT = selection.OUT = BASE / "evaluation/nacl"
    mixtures.TRIALS = liquid.TRIAL = BASE / "evaluation/md"
    for i, seed in enumerate(SEEDS["nacl"]):
        BRANCHES[seed] = BRANCHES[7401 + i]


def run(gpu):
    from mace.calculators import MACECalculator

    setup()
    name = ("nacl", "mgcl2")[gpu]
    if sha256(MPA) != MPA_HASH:
        raise ValueError("Changed model")
    melt.deadline = lambda: time.time() + 7200
    write(
        BASE / f"{name}-protocol.json",
        {
            "sampler": sha256(__file__),
            "seeds": SEEDS[name],
            "times": TIMES,
            "model": MPA_HASH,
            "steps": 20000,
            "role": "evaluation",
        },
    )
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        if name == "nacl":
            model = melt.Frozen(crystal())
        else:
            model = MACECalculator(
                model_paths=str(MPA),
                device="cuda",
                default_dtype="float32",
                enable_cueq=True,
            )
        for seed in SEEDS[name]:
            receipt = BASE / "screen" / f"{seed}.json"
            if receipt.exists():
                continue
            if name == "nacl":
                melt.branch(seed, model, gpu, 20000)
                selection.pool(seed)
                p = melt.OUT / "md" / str(seed) / "complete.json"
            else:
                mat = next(m for m in MATERIALS if m.name == name)
                if not mixtures.trial(mat, seed, model, gpu, 20000, False):
                    raise SystemExit(75)
                if not liquid.screen(name, seed)["passed"]:
                    raise ValueError("Liquid screen failed")
                p = liquid.TRIAL / name / str(seed) / "screen.json"
            write(
                receipt, {"seed": seed, "record": sha256(p), "source": sha256(__file__)}
            )
    write(
        BASE / f"{name}-sampled.json",
        {str(s): sha256(BASE / "screen" / f"{s}.json") for s in SEEDS[name]},
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
