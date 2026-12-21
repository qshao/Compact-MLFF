"""Build small audited NaCl receipts for the local research record."""

import sys
from pathlib import Path

import numpy as np

from audit_qe import audit
from salt_common import OUT, read, sha256, write
from structure import rdf

ARCHIVE = Path(__file__).parent / "evidence"
MS2 = OUT / "ms2"


def pilot():
    ds = read(OUT / "dataset.json")
    ids = read(OUT / "labels_complete.json")
    sel = read(OUT / "round2.json")
    if set(ids) != set(ds["cases"]) or set(sel["train"]) & set(sel["validation"]):
        raise ValueError("Invalid manifest")
    for k, v in ds["files"].items():
        if sha256(OUT / k) != v:
            raise ValueError("Changed split")
    remaining = 0.0
    successful = []
    ignored = []
    sources = []
    for pattern in ("pilot/*/*/result.json", "labels/*/result.json"):
        for path in sorted(OUT.glob(pattern)):
            folder = path.parent
            result = read(path)
            xml = audit(folder)
            successful.append(xml)
            used = next(k.split("/")[0] for k in result["files"])
            for p in sorted(folder.glob("attempt-*")):
                if p.name != used:
                    ignored.append(
                        {
                            "location": str(p.relative_to(OUT)),
                            "engine": sha256(p / "engine.log")
                            if (p / "engine.log").exists()
                            else None,
                        }
                    )
            label = next(
                (k for k, v in ds["cases"].items() if OUT / v["source"] == folder), None
            )
            if label is None:
                remaining += result["elapsed"]
            else:
                if sha256(path) != ids[label]:
                    raise ValueError(label)
                sources.append(label)
    if set(sources) != set(ids) or len(successful) != len(ids) + 3:
        raise ValueError("Incomplete receipts")
    times = np.array([case["seconds"] for case in ds["cases"].values()])
    report = {
        "manifest": sha256(OUT / "dataset.json"),
        "files": ds["files"],
        "selection": sel,
        "labels": len(ids),
        "teacher": ds["metrics"],
        "coverage": read(OUT / "coverage.json"),
        "teacher_offset_eV_atom": ds["teacher_minus_qe_train_eV_atom"],
        "seconds_min_median_max": np.percentile(times, [0, 50, 100]).tolist(),
        "gpu_minutes_accepted": float(times.sum() / 60),
        "gpu_minutes_comparators": remaining / 60,
        "unaccepted_attempts": ignored,
        "failed_labels": ds["failures"],
        "timing_scope": "QE job wall times with one assigned GPU per job, excludes unsuccessful attempts and initialization",
        "xml_count": len(successful),
        "max_parser_difference": {
            k: max(r[k] for r in successful)
            for k in ("energy_eV", "force_eV_A", "net_force")
        },
        "stderr_nonempty": sum(bool(r["stderr"]) for r in successful),
    }
    write(OUT / "report.json", report)
    write(ARCHIVE / "ms1-data.json", report)
    print(
        report["labels"],
        report["seconds_min_median_max"],
        report["teacher"]["validation"],
    )


def dynamics():
    arm = read(MS2 / "freeze.json")["arm"]
    stats = {}
    curves = {}
    for n in (64, 128, 256, 512, 1024):
        entry = {}
        curves[str(n)] = {}
        for name in ("mpa", arm):
            folder = MS2 / "lammps" / str(n) / name
            r = read(folder / "result.json")
            if (
                r["positions"] != sha256(folder / "positions.npz")
                or r["steps"] != 2000
                or r["dt_fs"] != 1
            ):
                raise ValueError("Invalid MD data")
            with np.load(folder / "positions.npz") as f:
                curve = rdf(f["positions"], f["cell"], f["numbers"])
            curves[str(n)][name] = curve
            entry[name] = {
                k: r[k]
                for k in (
                    "gpu",
                    "steps",
                    "dt_fs",
                    "ms_step",
                    "ns_day",
                    "rebuilds",
                    "min_A",
                    "input_hash",
                    "checkpoint",
                )
            }
            entry[name].update(
                energy_excursion_meV_atom=max(map(abs, r["delta_meV_atom"])),
                callback_max=float(np.max(r["checks"])),
                coordination=curve["11-17"]["coord_3.5"],
                median_ms_step=float(np.median(r["block_seconds"]) * 10),
            )
        for key in ("gpu", "input_hash"):
            if entry["mpa"][key] != entry[arm][key]:
                raise ValueError("Unmatched conditions")
        entry["speed_ratio"] = entry["mpa"]["ms_step"] / entry[arm]["ms_step"]
        stats[str(n)] = entry
        print(n, entry["speed_ratio"])
    write(MS2 / "rdf.json", curves)
    write(MS2 / "timings.json", stats)
    write(ARCHIVE / "ms2-md.json", stats)


if __name__ == "__main__":
    if "md" in sys.argv:
        dynamics()
    else:
        pilot()
