"""Export a verified local development bundle per salt study. No blind labels."""

import shutil
import sys
from pathlib import Path

from ase.io import read as load

from liquid import material_paths
from salt_common import read, sha256, write
from solvent_fit import LIQUIDS
from stages_qe import INDEX, STUDY
from transfer_data import MIX

ARCHIVE = Path(__file__).resolve().parent / "evidence"
CASES = {3: MIX, 4: ("mgcl2",), 5: ("reline",), 6: LIQUIDS}


def export(stage):
    dest = ARCHIVE / f"ms{stage}"
    md = STUDY / (f"ms{stage}" if stage != 4 else "mgcl2/response")
    files = {}

    def add(p, key):
        t = dest / key
        t.parent.mkdir(exist_ok=True, parents=True)
        if not t.exists():
            shutil.copyfile(p, t)
        if sha256(t) != sha256(p):
            raise ValueError("Changed artifact")
        files[key] = sha256(p)

    records = {}
    for name in CASES[stage]:
        root = STUDY / name
        if (root / "convergence/decision.json").exists():
            if not read(root / "convergence/decision.json")["passed"]:
                raise ValueError("Failed gate")
            add(root / "convergence/decision.json", f"{name}/reference.json")
        for split, offset in (("train", 9400), ("validation", 9500)):
            seed = offset + INDEX[name]
            folder = root / split
            rel = f"{name}/{split}"
            data = read(folder / "dataset.json")
            if sha256(folder / "data.extxyz") != data["file"]:
                raise ValueError("Changed split")
            src, trial = material_paths(name, seed)
            if not read(trial / "screen.json")["passed"]:
                raise ValueError("Invalid trajectory")
            frames = load(folder / "data.extxyz", ":")
            if len(frames) != len(data["records"]):
                raise ValueError("Count")
            for a in frames:
                k = a.info["config_id"]
                if (
                    a.info["role"] != split
                    or int(a.info["group_id"]) != seed
                    or a.info["system"] != name
                    or k not in data["records"]
                ):
                    raise ValueError("Split violation")
            for filename in ["selection.json", "dataset.json", "data.extxyz"]:
                add(folder / filename, f"{rel}/{filename}")
            add(src / "manifest.json", f"{rel}/input.json")
            add(trial / "screen.json", f"{rel}/screen.json")
            records[rel] = len(frames)
    for k in ("freeze", "validation", "decision", "cost"):
        p = md / f"{k}.json"
        if k in ("freeze", "validation") or (p.exists() and stage != 3):
            add(p, p.name)
    write(
        dest / "manifest.json",
        {
            "stage": stage,
            "counts": records,
            "files": files,
            "status": "development only",
            "blind_labels": False,
        },
    )
    print(stage, records)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        export(int(stage))
