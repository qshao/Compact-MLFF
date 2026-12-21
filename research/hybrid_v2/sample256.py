"""Checkpointed additional training melts. Use new seeds in a separate run tree."""

import sys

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
    read,
    sha256,
    write,
)
from salts import MATERIALS

BASE = ROOT / "runs/hybrid_v2/train256"
SEEDS = {"nacl": range(7601, 7616), "mgcl2": range(9201, 9213)}


def run(gpu):
    from mace.calculators import MACECalculator

    if sha256(MPA) != MPA_HASH:
        raise ValueError("Teacher mismatch")
    until = read(BASE / "window.json")["end"]
    # Scope the legacy sampler's paths and time budget to this worker process.
    melt.OUT = selection.OUT = BASE / "nacl"
    melt.deadline = lambda: until
    mixtures.TRIALS = liquid.TRIAL = BASE / "md"
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        models = {}
        for i in range(15):
            for name, seeds in SEEDS.items():
                if i >= len(seeds) or i % 2 != gpu:
                    continue
                seed = seeds[i]
                ready = BASE / "ready" / f"{seed}.json"
                if ready.exists():
                    continue
                if name == "nacl":
                    BRANCHES[seed] = BRANCHES[7401 + i % 3]
                    if name not in models:
                        models[name] = melt.Frozen(crystal())
                    melt.branch(seed, models[name], gpu, 20000)
                    selection.pool(seed)
                    record = BASE / "nacl/md" / str(seed) / "complete.json"
                else:
                    if name not in models:
                        models[name] = MACECalculator(
                            model_paths=str(MPA),
                            device="cuda",
                            default_dtype="float32",
                            enable_cueq=True,
                        )
                    mat = next(m for m in MATERIALS if m.name == name)
                    if not mixtures.trial(mat, seed, models[name], gpu, 20000, False):
                        raise SystemExit(75)
                    if not liquid.screen(name, seed)["passed"]:
                        raise ValueError("Liquid screen failed")
                    record = BASE / "md" / name / str(seed) / "screen.json"
                write(
                    ready,
                    {
                        "seed": seed,
                        "name": name,
                        "source": sha256(record),
                        "sampler": sha256(__file__),
                    },
                )
    write(BASE / f"sampled-{gpu}.json", {"gpu": gpu})


if __name__ == "__main__":
    run(int(sys.argv[1]))
