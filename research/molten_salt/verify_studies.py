"""Read-only verification of local development datasets, manifests and frozen fits."""

from pathlib import Path

import numpy as np
import torch
from ase.io import read as load

from ion_fit import restore
from ion_model import Ionic, graph
from mg_response import SPEC as MG
from mg_response import correction
from mixture_fit import SPEC as MIX
from mixture_fit import at, fraction
from molecule_model import Molecular
from nacl_package import example
from salt_common import read, sha256

EVIDENCE = Path(__file__).resolve().parent / "evidence"


def verify(stage):
    root = EVIDENCE / f"ms{stage}"
    manifest = read(root / "manifest.json")
    if manifest["blind_labels"]:
        raise ValueError("No blind labels in verification")
    for k, digest in manifest["files"].items():
        if sha256(root / k) != digest:
            raise ValueError(k)
    frozen = read(root / "freeze.json")
    val = read(root / "validation.json")
    ids = set()
    roles = {}
    for group, count in manifest["counts"].items():
        name, role = group.split("/")
        records = read(root / group / "dataset.json")
        if records["file"] != sha256(root / group / "data.extxyz"):
            raise ValueError("Split mismatch")
        frames = load(root / group / "data.extxyz", ":")
        if len(frames) != count:
            raise ValueError(group)
        for a in frames:
            key = a.info["config_id"]
            gid = str(a.info["group_id"])
            if (
                key in ids
                or a.info["role"] != role
                or a.info["system"] != name
                or key not in records["records"]
                or role != roles.setdefault(gid, role)
            ):
                raise ValueError("Invalid split")
            ids.add(key)
        if role != "validation":
            continue
        for k, rec in (val if stage == 4 else val[name]).items():
            energies = []
            diff = []
            if stage == 3:
                model = restore(
                    at(frozen["models"][k], fraction(frames)[0]), Ionic(MIX)
                )
            elif stage == 4:
                fit = frozen["fits"][k]
                model = restore(fit, Ionic(MG))
            else:
                model = Molecular(frames[0], read(root / group / "input.json"))
                fit = frozen["models"][k]
                model.w[: len(fit["weights"])] = torch.tensor(
                    fit["weights"], dtype=torch.double
                )
            for a in frames:
                if stage in (3, 4):
                    e, f = model.predict(graph(a, model.species))
                    e = float(e)
                    f = f.numpy()
                    if stage == 4 and fit["iterations"]:
                        q, _ = correction(a, fit["iterations"])
                        e += q[0]
                        f += q[1:].reshape(-1, 3)
                else:
                    e, f = model.predict(a)
                    e += len(a) * fit["offsets_eV_atom"][name]
                energies.append(1000 * (e - a.get_potential_energy()) / len(a))
                diff.append(f - a.get_forces())
            np.testing.assert_allclose(
                np.sqrt(np.mean(np.square(energies))),
                rec["energy_meV_atom"],
                atol=1e-6,
                rtol=0,
            )
            np.testing.assert_allclose(
                np.sqrt(np.mean(np.square(diff))), rec["all"]["rmse"], atol=1e-8, rtol=0
            )
            np.testing.assert_allclose(
                np.linalg.norm(diff, axis=-1).max(),
                rec["all"]["max"],
                atol=1e-7,
                rtol=0,
            )
    print(
        f"MS{stage} checked {len(ids)} configurations and reproduced validation errors"
    )


def nacl():
    root = EVIDENCE / "nacl"
    values = read(root / "validation.json")
    train = load(root / "train.extxyz", ":")
    valid = load(root / "validation.extxyz", ":")
    if (
        len(train) != 40
        or len(valid) != 8
        or any(str(a.info["group_id"]) != "7404" for a in valid)
        or any(str(a.info["group_id"]) not in {"7401", "7402", "7403"} for a in train)
    ):
        raise ValueError("NaCl split")
    for arm, rec in values.items():
        model = restore(read(root / f"{arm}.json"))
        energy = []
        forces = []
        for a in valid:
            e, f = model.predict(graph(a))
            energy.append(1000 * (float(e) - a.get_potential_energy()) / len(a))
            forces.append(f.numpy() - a.get_forces())
        np.testing.assert_allclose(
            np.sqrt(np.mean(np.square(energy))),
            rec["energy_meV_atom"],
            atol=1e-6,
            rtol=0,
        )
        np.testing.assert_allclose(
            np.sqrt(np.mean(np.square(forces))), rec["all"]["rmse"], atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            np.linalg.norm(forces, axis=-1).max(), rec["all"]["max"], atol=1e-7, rtol=0
        )
    print(
        "MS1–MS2 checked 48 configurations and reproduced all four validation results"
    )


if __name__ == "__main__":
    nacl()
    example()
    for stage in (3, 4, 5, 6):
        verify(stage)
