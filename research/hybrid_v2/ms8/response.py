"""Separate central Mg force changes from the fitted and fixed energy terms."""

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .information import BASE, FAMILIES, OUT, collect, frames, query, vector


def rms(v):
    return float(np.mean(np.sum(v * v, axis=-1)) ** 0.5)


def decompose():
    name = "mgcl2"
    report = collect.verify(BASE, name)
    folder = OUT / name
    path = folder / "evaluation.npz"
    if sha256(path) != read(folder / "evaluation.json")["hash"]:
        raise ValueError("Changed evaluation design")
    data = frames(name, "evaluation", report)
    sites = np.array([a.info["site"] for a in data[::2]])
    reference = np.array(
        [
            (b.get_forces() - a.get_forces())[site]
            for a, b, site in zip(data[::2], data[1::2], sites, strict=True)
        ]
    )
    results = {"reference": rms(reference)}
    with np.load(path) as z:
        q = query(name, z["X"], sites)
        for family in FAMILIES:

            def local(arm, family=family):
                weights = read(BASE / "fits" / name / f"{family}-{arm}.json")["fit"][
                    "weights"
                ]
                return (q @ weights).reshape(-1, 3)

            err = vector(name, z[family], sites)[:, 0]
            baseline = local("baseline")
            fixed = reference + err - baseline
            row = {
                "local": rms(baseline),
                "fixed": rms(fixed),
                "fixed_error": rms(fixed - reference),
            }
            for arm in ("baseline", "ordinary", "targeted"):
                change = local(arm) - baseline
                error = rms(err + change)
                np.testing.assert_allclose(
                    error,
                    report["results"][family]["models"][arm]["endpoint"],
                    atol=1e-8,
                )
                row[arm] = {"error": error, "update": rms(change)}
                if rms(change) > 0:
                    row[arm]["alignment"] = float(
                        -np.sum(change * err)
                        / np.linalg.norm(change)
                        / np.linalg.norm(err)
                    )
            results[family] = row
    write(folder / "response.json", results)
    print(results)


if __name__ == "__main__":
    decompose()
