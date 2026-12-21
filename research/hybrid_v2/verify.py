"""Re-score the packaged fits through autograd without accessing design caches."""

from dataclasses import asdict

import numpy as np
from ion_model import graph

from .pilot import ARMS, HERE, PACKAGE, Hybrid, contacts, frames, read, sha256


def verify():
    report = read(HERE / "results.json")
    freeze = read(HERE / "freeze.json", report["freeze"])
    for path in [
        HERE / "pilot.py",
        HERE / "model.py",
        HERE / "train_contacts.json",
        PACKAGE / "train.extxyz",
        HERE.parent / "molten_salt/ion_fit.py",
        HERE.parent / "molten_salt/ion_model.py",
    ]:
        if sha256(path) != freeze["sources"][path.name]:
            raise ValueError(f"Changed input {path}")
    if (
        sha256(PACKAGE / "validation.extxyz") != report["validation"]
        or sha256(HERE / "validation_contacts.json") != report["contacts"]
    ):
        raise ValueError("Changed diagnostic data")
    valid = frames("validation")
    probes = list(contacts(valid, "validation"))
    graphs = [graph(a) for a in valid]
    checked = 0
    for ds in ("ordinary", "targeted"):
        fits = freeze["fits"][ds]
        choice = min(fits, key=lambda k: fits[k]["cv_loss"])
        if choice != freeze["selected"][ds] or choice != report["selected"][ds]:
            raise ValueError("Selection mismatch")
        for name, m in ARMS.items():
            import json

            if json.loads(json.dumps(asdict(m))) != freeze["modules"][name]:
                raise ValueError("Modules changed")
            model = Hybrid(m, fits[name])
            row = report["results"][ds][name]
            v = row["validation"]
            de, df = [], []
            for a, g in zip(valid, graphs, strict=True):
                e, f = model.predict(g)
                de.append((float(e) - a.get_potential_energy()) / len(a))
                df.append(f.numpy() - a.get_forces())
            norms = np.linalg.norm(df, axis=-1)
            np.testing.assert_allclose(
                [
                    1000 * np.sqrt(np.mean(np.square(de))),
                    np.sqrt(np.mean(np.square(df))),
                    np.percentile(norms, 95),
                    norms.max(),
                ],
                [
                    v["energy_meV_atom"],
                    v["all"]["rmse"],
                    v["all"]["p95"],
                    v["all"]["max"],
                ],
                rtol=0,
                atol=1e-8,
            )
            for (b, i, j, u), rec in zip(probes, row["stress"], strict=True):
                pred = model.predict(graph(b))[1].numpy()
                ref = b.get_forces()
                np.testing.assert_allclose(
                    [
                        b.get_distance(i, j, mic=True),
                        (pred[j] - pred[i]) @ u / 2,
                        (ref[j] - ref[i]) @ u / 2,
                        np.linalg.norm(pred - ref, axis=1).max(),
                    ],
                    [rec["r"], rec["pred"], rec["qe"], rec["max_vector"]],
                    rtol=0,
                    atol=1e-8,
                )
            checked += 1
    print(f"Verified {checked} NaCl fits")


if __name__ == "__main__":
    verify()
