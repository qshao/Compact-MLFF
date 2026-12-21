"""Independent validation melts. Reuse the screened sampling implementation."""

import sys

import torch

from liquid import screen
from mixtures import trial
from salt_common import MPA, MPA_HASH, lease, sha256
from salts import MATERIALS


def run(gpu, names, preempt):
    from mace.calculators import MACECalculator

    if sha256(MPA) != MPA_HASH:
        raise ValueError("Unpinned teacher")
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        calc = MACECalculator(
            model_paths=str(MPA),
            device="cuda",
            default_dtype="float32",
            enable_cueq=True,
        )
        for name in names:
            mat = next(
                m
                for m in MATERIALS
                if m.name == name and m.stage <= 4 and m.split == "pool"
            )
            seed = 9500 + MATERIALS.index(mat)
            if not trial(mat, seed, calc, gpu, 20000, preempt):
                return
            if not screen(name, seed)["passed"]:
                raise ValueError("Validation melt failed")


if __name__ == "__main__":
    run(
        int(sys.argv[1]),
        [n for n in sys.argv[2:] if n != "--yield"],
        "--yield" in sys.argv[2:],
    )
