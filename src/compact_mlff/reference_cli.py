"""Evaluate a single standalone ASE-readable geometry on one physical GPU."""

import argparse
from pathlib import Path

from ase.io import read

from compact_mlff.project import project_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("qe", "pyscf", "xtb", "lammps"))
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--gpu", type=int, choices=(0, 1), required=True)
    parser.add_argument(
        "--startup-only", action="store_true", help="Initialize QE or GPU4PySCF without SCF"
    )
    args = parser.parse_args()
    try:
        root = project_root()
    except ValueError as exc:
        parser.error(str(exc))
    from compact_mlff_engines import GPUReference

    args.config = args.config or root / "configs/gpu_engines.yaml"
    frames = read(args.geometry, index=":")
    if len(frames) != 1:
        parser.error("Provide exactly one geometry per call")
    evaluator = GPUReference(args.engine, args.config, args.output, args.gpu)
    if args.startup_only:
        print(evaluator.startup(frames[0]))
        return
    result = evaluator.evaluate(frames[0])
    print(Path(result.diagnostics["directory"]) / "result.json")


if __name__ == "__main__":
    main()
