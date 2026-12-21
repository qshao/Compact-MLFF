"""Record composition-specific PAW metadata and unrelaxed input checks."""

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter

from ase.io import read as load

from salt_common import OUT, ROOT, read, sha256, write
from salts import MATERIALS

BASE = OUT.parent


def paw_files():
    files = {}
    for folder in (
        ROOT / "runs/p7/gpu_engines_001/pseudo",
        OUT / "pseudo",
        BASE / "pslibrary",
    ):
        for path in folder.glob("*.UPF"):
            header = ET.fromstring(
                re.search(r"<PP_HEADER\b[^>]*?/>", path.read_text()).group(0)
            ).attrib
            sym = header["element"].strip()
            if (
                sym != path.name.split(".")[0]
                or header["pseudo_type"] != "PAW"
                or header["functional"].split() != ["SLA", "PW", "PBX", "PBC"]
            ):
                raise ValueError(path)
            files[sym] = {
                "name": path.name,
                "sha256": sha256(path),
                "valence": float(header["z_valence"]),
                "wfc": float(header["wfc_cutoff"]),
                "rho": float(header["rho_cutoff"]),
            }
    return files


def check(root):
    pp = paw_files()
    cases = {}
    for mat in MATERIALS:
        folder = root / mat.name / str(8300 + mat.stage)
        record = read(folder / "manifest.json")
        a = load(folder / "cell.extxyz")
        if (
            record["geometry_sha256"] != sha256(folder / "cell.extxyz")
            or sum(record["formal_fragment_charges"])
            or record["atoms"] != len(a)
            or record["split"] != mat.split
        ):
            raise ValueError(mat.name)
        elements = Counter(a.get_chemical_symbols())
        valence = sum(pp[sym]["valence"] * n for sym, n in elements.items())
        if not valence.is_integer() or valence % 2:
            raise ValueError("Check spin or cell")
        cutoffs = [
            math.ceil(max(pp[sym][k] for sym in elements)) for k in ("wfc", "rho")
        ]
        cases[mat.name] = {
            "atoms": len(a),
            "electrons": valence,
            "paw_lower_bounds": cutoffs,
            "split": mat.split,
            "requires_periodic_images": bool(min(a.cell.lengths()) <= 12),
            "formula": record["formula"],
            "status": record["status"],
            "geometry": record["geometry_sha256"],
        }
        print(mat.name, len(a), valence, cutoffs)
    write(root / "preflight.json", {"pseudopotentials": pp, "systems": cases})


if __name__ == "__main__":
    check(BASE / "inputs-003")
