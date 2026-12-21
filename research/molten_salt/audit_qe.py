"""Compare parsed PWSCF results with the independent XML representation."""

import xml.etree.ElementTree as ET

import numpy as np
from ase.units import create_units

from salt_common import OUT, read, sha256, write


def audit(folder):
    result = read(folder / "result.json")
    key = next(k for k in result["files"] if k.endswith("/engine.log"))
    run = (folder / key).parent
    if sha256(folder / key) != result["files"][key]:
        raise ValueError("Altered output")
    xml = run / "scratch/pwscf.save/data-file-schema.xml"
    root = ET.parse(xml).getroot().find("output")
    if root.findtext("convergence_info/scf_conv/convergence_achieved") != "true":
        raise ValueError("SCF not converged")
    units = create_units("2006")
    e = float(root.findtext("total_energy/etot")) * units.Hartree
    f = (
        np.array(root.findtext("forces").split(), float).reshape(-1, 3)
        * units.Hartree
        / units.Bohr
    )
    de = abs(e - result["energy"])
    df = np.max(np.abs(f - result["forces"]))
    drift = np.linalg.norm(f.sum(axis=0))
    if not (de < 1e-6 and df < 1e-6 and drift < 1e-3):
        raise ValueError((de, df, drift))
    return {
        "xml": sha256(xml),
        "energy_eV": float(de),
        "force_eV_A": float(df),
        "net_force": float(drift),
        "stderr": (run / "stderr.log").read_text().splitlines(),
    }


def scan():
    records = {}
    for pattern in ("pilot/*/*/result.json", "labels/*/result.json"):
        for p in OUT.glob(pattern):
            records[str(p.parent.relative_to(OUT))] = audit(p.parent)
    write(OUT / "xml-audit.json", records, replace=True)
    print(
        "checked",
        len(records),
        "max deviations",
        *(
            max(row[k] for row in records.values())
            for k in ("energy_eV", "force_eV_A", "net_force")
        ),
    )


if __name__ == "__main__":
    scan()
