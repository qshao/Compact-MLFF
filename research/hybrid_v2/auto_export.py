"""Local publication-free packaging of unqualified MS7.5 research artifacts."""

import sys
from pathlib import Path
from shutil import copyfile

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .auto_physics import DECAY, MODES, ROOT
from .curve_data import HERE, SPEC

PACKAGE = HERE / "automated"


def export(include_md):
    source = ROOT / ("results.json" if include_md else "static.json")
    summary = read(source)
    for name in MODES:
        root = ROOT / name
        fit = read(root / "search/full.json", summary[name]["fit"])["fit"]
        write(
            PACKAGE / f"{name}-fit.json",
            {"status": "research_only", "selection": summary[name]["fit"], "fit": fit},
        )
        for key in ("candidates.extxyz", "candidates.json"):
            dest = PACKAGE / f"{name}-{key}"
            if dest.exists() and sha256(dest) != sha256(root / key):
                raise ValueError("Existing export changed")
            copyfile(root / key, dest)
    write(PACKAGE / source.name, summary)
    write(
        PACKAGE / (source.stem + "-files.json"),
        {
            p.name: sha256(p)
            for p in PACKAGE.iterdir()
            if p.name == source.name or p.name.startswith(("mgcl2-", "nacl-"))
        },
    )


def reference(name, a, folder=PACKAGE):
    if name not in MODES or set(a.get_chemical_symbols()) != set(SPEC[name].symbols):
        raise ValueError("Wrong species")
    file = f"{name}-fit.json"
    rec = read(Path(folder) / file, read(Path(folder) / "static-files.json")[file])
    fit = rec["fit"]
    if (
        rec["status"] != "research_only"
        or fit["system"] != name
        or fit["mode"] not in MODES[name]
        or fit["decay"] not in DECAY
        or fit["width"] != len(fit["weights"])
        or fit["width"] not in (372, 702)
        or len(fit["amplitudes"]) != 3
        or not all(0.05 - 1e-8 <= v <= 2 + 1e-8 for v in fit["amplitudes"])
        or not np.isfinite([*fit["weights"], fit["offset"]]).all()
    ):
        raise ValueError("Invalid fit")
    from .auto_ewald import corrected

    return corrected(name, fit, a)


if __name__ == "__main__":
    export("--static" not in sys.argv)
