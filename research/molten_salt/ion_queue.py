"""Molecular ionic-liquid work queue with isolated gates and matched controls."""

import sys

from campaign import claim
from dispatch import wait
from liquid import material_paths
from pipeline import task
from salt_common import read, write
from solvent_fit import LIQUIDS
from stages_qe import INDEX, STUDY


def execute(gpu):
    if gpu not in (0, 1):
        raise ValueError("Single GPU only")
    # Prioritize the DES evaluation and an independent mixture split.
    wait([STUDY / "ms5/validation.json"], 8)
    wait([STUDY / "licl-025/train/dataset.json"], 8)
    order = LIQUIDS if gpu == 1 else (LIQUIDS[1], LIQUIDS[2], LIQUIDS[0])
    for name in order:
        path = STUDY / name
        with claim(path / "production.lock") as mine:
            if not mine or (path / "validation/dataset.json").exists():
                continue
            wait(
                [
                    material_paths(name, k + INDEX[name])[1] / "screen.json"
                    for k in (9400, 9500)
                ],
                6,
            )
            task(gpu, "solvent_pipeline", "label", name)
    wait([STUDY / n / "validation/dataset.json" for n in LIQUIDS], 12)
    root = STUDY / "ms6"
    if gpu == 0:
        task(gpu, "solvent_fit", "fit", 6)
    wait([root / "validation.json"], 4)
    results = read(root / "validation.json")
    for name in order:
        with claim(root / name / "benchmark.lock") as mine:
            if not mine or (root / name / "benchmark.json").exists():
                continue
            r = results[name]["joint"]
            ok = (
                r["energy_meV_atom"] <= 5
                and r["all"]["rmse"] <= 0.1
                and r["all"]["p95"] <= 0.35
                and r["all"]["max"] <= 0.8
            )
            if ok:
                task(gpu, "solvent_md", name, "matched", 1, 2, 4, 8, mace=True)
            else:
                # Measure only the screened baseline. Never time a rejected force field in MD.
                task(gpu, "solvent_md", name, "teacher", 1, 2, 4, mace=True)
            write(
                root / name / "benchmark.json",
                {"joint_qualified_for_timing": ok, "gpu": gpu},
            )


if __name__ == "__main__":
    execute(int(sys.argv[1]))
