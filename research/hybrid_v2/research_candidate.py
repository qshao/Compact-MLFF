"""Portable MS7 research parameters and a CPU correctness reference."""

import sys

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .curve_data import HERE, SPEC
from .robust_checks import predict
from .robustness import ROOT

FOLDER = HERE / "refinement"
CHOICE = {"nacl": "quarter", "mgcl2": "base"}


def export():
    for name, arm in CHOICE.items():
        source = ROOT / f"{name}.json"
        checks = read(ROOT / f"{name}-{arm}-checks.json")
        if checks["source"] != sha256(source) or not checks["numerical_pass"]:
            raise ValueError("Candidate needs numerical checks")
        fit = read(source)
        write(
            FOLDER / f"{name}.json",
            {
                "system": name,
                "arm": arm,
                "training": fit["manifest"],
                "source": checks["source"],
                "qualification": "research_only",
                "parameters": fit["results"][arm]["fit"],
            },
        )


def reference(name, atoms):
    rec = read(FOLDER / f"{name}.json")
    fit = rec["parameters"]
    if (
        rec["system"] != name
        or rec["arm"] != CHOICE[name]
        or set(atoms.get_chemical_symbols()) != set(SPEC[name].symbols)
    ):
        raise ValueError("Unexpected salt or core")
    if (
        len(fit["weights"]) != 702
        or not np.isfinite([fit["offset"], *fit["weights"]]).all()
    ):
        raise ValueError("Invalid fit")
    return predict(name, fit, atoms)


if __name__ == "__main__" and sys.argv[1:] == ["--export"]:
    export()
