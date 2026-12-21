"""Export species-resolved DFT error records, trajectory provenance and separate splits."""

import os
import tempfile

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as read_atoms
from ase.io import write as write_atoms

from campaign import path_for, validated
from salt_common import OUT, read, sha256, write
from selection import candidates, fingerprint, frame


def errors(d):
    magnitude = np.linalg.norm(d, axis=-1)
    return {
        "rmse": float(np.mean(d**2) ** 0.5),
        "max": float(magnitude.max()),
        **{f"p{k}": float(np.percentile(magnitude, k)) for k in (75, 95, 99)},
    }


def export():
    hashes = read(OUT / "labels_complete.json")
    selection = read(OUT / "round2.json")
    train, valid = candidates()
    keys = selection["train"] + selection["validation"]
    if set(keys) != set(hashes) or len(keys) != len(set(keys)):
        raise ValueError("Receipts do not cover selection")
    seen = set()
    catalog = {
        "recipe": read(OUT / "pilot/decision.json"),
        "files": {},
        "cases": {},
        "metrics": {},
    }
    for role, pool in (("train", train), ("validation", valid)):
        frames = []
        e = []
        f = []
        for key in selection[role]:
            row = pool[key]
            sig = fingerprint(row)
            if sig in seen:
                raise ValueError("Duplicated geometry")
            seen.add(sig)
            a = frame(row)
            src = path_for(key)
            if sha256(src / "result.json") != hashes[key]:
                raise ValueError("Modified label")
            label = validated(key, row)
            a.info.update(
                config_id=key,
                group_id=key.split("-")[0],
                role=role,
                challenge=key.endswith("-d"),
            )
            a.calc = SinglePointCalculator(
                a, energy=label["energy"], forces=np.asarray(label["forces"])
            )
            if "F" in row:
                e.append((row["E"] - label["energy"]) / len(a))
                f.append(np.asarray(row["F"]) - label["forces"])
                a.info["mace_eV"] = row["E"]
                a.new_array("mace_forces", np.asarray(row["F"]))
            catalog["cases"][key] = {
                "fingerprint": sig,
                "receipt": hashes[key],
                "seconds": label["elapsed"],
                "role": role,
                "source": str(src.relative_to(OUT)),
            }
            frames.append(a)
        if role == "train":
            offset = float(np.mean(e))
            catalog["teacher_minus_qe_train_eV_atom"] = offset
        df = np.stack(f)
        catalog["metrics"][role] = {
            "original_count": len(f),
            "energy_meV_atom": float(
                1000 * np.mean((np.array(e) - offset) ** 2) ** 0.5
            ),
            "all": errors(df),
            **{
                sym: errors(df[:, a.numbers == z])
                for sym, z in (("Na", 11), ("Cl", 17))
            },
        }
        dest = OUT / f"{role}.extxyz"
        with tempfile.NamedTemporaryFile(
            dir=OUT, suffix=".extxyz", delete=False
        ) as tmp:
            write_atoms(tmp.name, frames, format="extxyz")
            for b, c in zip(read_atoms(tmp.name, ":"), frames, strict=True):
                if b.info["config_id"] != c.info["config_id"]:
                    raise ValueError("Alignment")
                np.testing.assert_allclose(b.get_forces(), c.get_forces(), atol=1e-8)
                np.testing.assert_allclose(
                    b.get_potential_energy(),
                    c.get_potential_energy(),
                    atol=1e-7,
                    rtol=0,
                )
            if dest.exists() and sha256(dest) != sha256(tmp.name):
                raise ValueError("Changed export")
            os.replace(tmp.name, dest)
        catalog["files"][dest.name] = sha256(dest)
    catalog["unselected"] = sorted((train.keys() | valid.keys()) - set(keys))
    catalog["accepted_gpu_minutes"] = (
        sum(r["seconds"] for r in catalog["cases"].values()) / 60
    )
    catalog["trajectory_sources"] = {
        str(seed): sha256(OUT / "md" / str(seed) / "complete.json")
        for seed in range(7401, 7405)
    }
    catalog["failures"] = [
        str(p.relative_to(OUT)) for p in sorted(OUT.glob("labels/*/error-*.json"))
    ]
    write(OUT / "dataset.json", catalog)
    print(catalog["metrics"])
    return catalog


if __name__ == "__main__":
    export()
