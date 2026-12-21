"""Post hoc checks of the selected 256-frame models and fixed-ridge contact control."""

import numpy as np
from ion_fit import regress
from ion_model import graph

from compact_mlff.study.storage import read, sha256, write

from .curve_data import OUT, SPEC, arrays, train
from .curve_eval import energy, evaluate, predict, verify
from .curve_fit import stats, targets
from .pilot import contacts, frames


def run():
    report = {"source": sha256(__file__), "metrics": sha256(OUT / "metrics.json")}
    for name, spec in SPEC.items():
        path = OUT / f"{name}-freeze.json"
        if read(OUT / "metrics.json")[name]["freeze"] != sha256(path):
            raise ValueError("Changed fit")
        runs = verify(name, path)["runs"]
        top = runs["256"]
        key = top["selected"]
        p = top["fits"][key]
        trainset = train(name)
        D, y = arrays(name, trainset)
        residual = D[:, :, :702] @ p["weights"] - targets(D, y)[key.split("_")[1]]
        residual[:, 0] += len(trainset[0]) * p["offset"]
        np.testing.assert_allclose(
            stats(residual)["rmse"], p["train"]["rmse"], rtol=1e-9
        )
        fd = []
        for i in (0, 31, 63, 127, 255):
            g = graph(trainset[i], spec)
            e, f = predict(name, key, p, g)
            np.testing.assert_allclose(
                np.r_[e, f.ravel()] - y[i], residual[i], rtol=0, atol=1e-8
            )
            d = np.random.default_rng(i).normal(size=g[0].shape)
            d /= np.linalg.norm(d)
            h = 1e-5
            energies = [
                energy(name, key, p, (g[0] + sign * h * d, *g[1:])).item()
                for sign in (1, -1)
            ]
            fd.append(float(abs((energies[0] - energies[1]) / (2 * h) + (d * f).sum())))
        if max(fd) > 1e-4:
            raise ValueError("Directional derivative failed")
        report[name] = {"model": key, "max_directional_error": max(fd)}
        if name == "nacl":
            valid = frames("validation")
            probes = list(contacts(valid, "validation"))
            for subset in ("ordinary250", "contact250"):
                idx = runs[subset]["indices"]
                # ion_fit expects the final four columns to start with the fixed core.
                X = np.pad(D[idx], ((0, 0), (0, 0), (0, 2)))
                w, b = regress(X, y[idx], "local", 702, len(trainset[0]))[
                    p["ridge"], 0.0
                ]
                fitted = {
                    "weights": w.tolist(),
                    "offset": float(b),
                    "ridge": p["ridge"],
                }
                score = evaluate((name, key, fitted, valid, probes))
                report[subset] = {"fit": fitted, "metrics": score}
                print(
                    subset,
                    p["ridge"],
                    score["rmse"],
                    score["stress_max"],
                    score["stress"][1]["separation"],
                )
        print(name, report[name])
    write(OUT / "checks.json", report)


if __name__ == "__main__":
    run()
