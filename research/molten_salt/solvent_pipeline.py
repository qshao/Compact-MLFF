"""Checkpoint-by-checkpoint progression for nonreactive molecular trials."""

import sys

from liquid import material_paths
from pipeline import task
from salt_common import read, sha256, write
from stages_qe import INDEX, STUDY


def run(gpu, name, mode):
    if name not in ("emim-bf4", "bmim-bf4", "emim-tfsi", "reline"):
        raise ValueError("Reserved")
    folder = STUDY / name
    if mode == "probe":
        task(gpu, "solvent", 500, name, mace=True)
        paths = [material_paths(name, k + INDEX[name])[1] for k in (9400, 9500)]
        if not all(read(p / "state.json")["step"] >= 500 for p in paths):
            raise ValueError("Incomplete probe")
        write(
            folder / "molecular-probe.json",
            {"inputs": [sha256(p / "protocol.json") for p in paths]},
        )
    elif mode == "sample":
        if not (folder / "molecular-probe.json").is_file():
            raise ValueError("Need probe")
        task(gpu, "solvent", 40000, name, mace=True)
        task(gpu, "solvent_screen", name)
    elif mode == "label":
        for k in (9400, 9500):
            if not read(material_paths(name, k + INDEX[name])[1] / "screen.json")[
                "passed"
            ]:
                raise ValueError("Rejected")
        task(gpu, "stages_qe", name)
        task(gpu, "solvent_fit", name)
        if name == "reline":
            task(gpu, "solvent_fit", "fit", 5)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    for name in sys.argv[3:]:
        for mode in sys.argv[2].split(","):
            run(gpu, name, mode)
