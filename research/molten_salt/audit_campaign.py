"""Count only independently verified QE results and reconcile fresh-scratch retries."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_qe import audit
from salt_common import OUT, read, sha256, write

FOLDER = OUT.parent


def study(path):
    parts = path.relative_to(FOLDER).parts
    if parts[0] == OUT.name:
        return "MS2" if parts[1] == "ms2" else "MS1"
    if parts[1].startswith("licl-") or parts[1] == "ms3":
        return "MS3"
    if parts[1] == "mgcl2":
        return "MS4"
    if parts[1] == "reline":
        return "MS5"
    return "MS6"


def run():
    records = defaultdict(list)
    used = set()
    for root in (OUT, FOLDER / "reference-001"):
        for p in sorted(root.rglob("identity.json")):
            folder = p.parent
            if folder == OUT / "startup":
                continue
            v = read(folder / "result.json")
            iden = read(p)
            if not v["scf_converged"] or v["gpu_count"] != 1 or v["version"] != "7.6":
                raise ValueError(p)
            if len(v["forces"]) != len(iden["numbers"]):
                raise ValueError("Atom count")
            for k, h in v["files"].items():
                if sha256(folder / k) != h:
                    raise ValueError(folder / k)
                used.add((folder / k).parent)
            xml = audit(folder)
            records[study(folder)].append(
                {
                    "path": str(folder.relative_to(FOLDER)),
                    "seconds": v["elapsed"],
                    "identity": sha256(p),
                    "receipt": sha256(folder / "result.json"),
                    "xml": xml["xml"],
                    "energy_deviation_eV": xml["energy_eV"],
                    "force_deviation_eV_A": xml["force_eV_A"],
                    "has_stderr": bool(xml["stderr"]),
                }
            )
    ignored = [
        str(p.relative_to(FOLDER))
        for d in (OUT, FOLDER / "reference-001")
        for p in sorted(d.rglob("attempt-*"))
        if p.is_dir() and p not in used
    ]
    summary = {
        k: {
            "jobs": len(v),
            "gpu_minutes": sum(e["seconds"] for e in v) / 60,
            "median_s": float(np.median([e["seconds"] for e in v])),
            "stderr_count": sum(e["has_stderr"] for e in v),
            "max_energy_delta": max(e["energy_deviation_eV"] for e in v),
            "max_force_delta": max(e["force_deviation_eV_A"] for e in v),
        }
        for k, v in records.items()
    }
    print(summary)
    print(ignored)
    if {k: v["jobs"] for k, v in summary.items()} != {
        "MS1": 51,
        "MS2": 13,
        "MS3": 54,
        "MS4": 23,
        "MS5": 11,
        "MS6": 37,
    }:
        raise ValueError(
            "Reconcile each stage with its declared label, convergence and evaluation counts"
        )
    report = {"summary": summary, "unused_attempts": ignored, "verified": records}
    write(FOLDER / "reference-audit.json", report)
    write(Path(__file__).parent / "evidence/reference-audit.json", report)


if __name__ == "__main__":
    run()
