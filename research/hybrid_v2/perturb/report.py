"""Verify raw, paired and held-melt GPU metrics. Package immutable local evidence."""

from pathlib import Path

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from . import metrics
from .plan import OUT, ROOT

HERE = Path(__file__).parent / "evidence"


def slopes(v, rows, h):
    pair = metrics.projected(v, rows)
    radial = metrics.differences(pair, 0) / (2 * h)
    neighbor = metrics.differences(pair, 1) / (2 * h)
    return {
        "force": pair.tolist(),
        "radial": radial.tolist(),
        "neighbor": neighbor.tolist(),
    }


def report(folder):
    # The portable recipe uses relative paths. The original receipts retain
    # the digest of the workstation profile, including its absolute paths.
    recipe = sha256(folder / "mgcl2-qe.json")
    if recipe == "05c27a9fd0efbd82db6fe0ad0ca33db672ab1d6daffe84ddba0d921847150a03":
        recipe = "527693353edd8cdb4cff217f61ba8922e0ab22334a9ada830105cb272e995617"
    plan = read(folder / "plan.json")
    labels = read(folder / "labels.json")
    results = read(folder / "results.json")
    replay = read(folder / "gpu-replay.json")
    if replay["results"] != sha256(folder / "results.json") or labels["plan"] != sha256(
        folder / "plan.json"
    ):
        raise ValueError("Changed evidence")
    ref = np.asarray(labels["values"])
    rows = plan["rows"]
    if ref.shape != (16, 289) or len(rows) != 16:
        raise ValueError("Missing label")
    for row, receipt in zip(rows, labels["receipts"], strict=True):
        record = read(folder / "qe" / row["id"] / "result.json", receipt["result"])
        read(folder / "qe" / row["id"] / "audit.json", receipt["audit"])
        identity = read(
            folder / "qe" / row["id"] / "identity.json", receipt["identity"]
        )
        if identity["row"] != row or identity["recipe"] != recipe:
            raise ValueError("Wrong geometry")
        np.testing.assert_array_equal(
            ref[rows.index(row)], np.r_[record["energy"], np.ravel(record["forces"])]
        )
    truth = slopes(ref, rows, plan["h"])
    out = {"reference": truth}
    for mode, arms in results.items():
        for arm, data in arms.items():
            key = f"{mode}-{arm}"
            pred = np.array(replay["predictions"][key])
            s = slopes(pred, rows, plan["h"])
            for axis in ("neighbor", "radial"):
                s[axis + "_rmse"] = metrics.rms(np.subtract(s[axis], truth[axis]))
                s[axis + "_sign_matches"] = int(
                    (np.sign(s[axis]) == np.sign(truth[axis])).sum()
                )
            for k, fold in enumerate(data["folds"]):
                bundle = folder / arm / f"fold-{k}-{mode}.json"
                read(bundle, fold["model"])
                if any(r["seed"] not in fold["held"] for r in rows[k * 4 : k * 4 + 4]):
                    raise ValueError("Fold")
            read(folder / arm / f"model-{mode}.json", data["model"])
            if arm != "original":
                path = replay["nve"][key]
                read(folder / arm / f"nve-{mode}.json", path["trajectory"])
            out[key] = s
    return out


def package():
    files = [
        "plan",
        "benchmark",
        "analysis",
        "design",
        "features",
        "contacts",
        "freeze",
        "mgcl2-qe",
        "labels",
        "gpu-replay",
        "results",
    ]
    for name in files:
        write(HERE / f"{name}.json", read(OUT / f"{name}.json"))
    for row in read(HERE / "plan.json")["rows"]:
        for name in ("result", "identity", "audit"):
            path = Path("qe") / row["id"] / f"{name}.json"
            write(HERE / path, read(OUT / path))
    for mode in read(HERE / "plan.json")["modes"]:
        for arm in ("original", "additional", "response"):
            source = ROOT if arm == "original" else OUT / arm
            names = [f"fold-{k}-{mode}" for k in range(4)] + [f"model-{mode}"]
            if arm != "original":
                names.append(f"nve-{mode}")
            for name in names:
                write(HERE / arm / f"{name}.json", read(source / f"{name}.json"))
    write(HERE / "slopes.json", report(HERE))
    write(
        HERE / "manifest.json",
        {
            str(p.relative_to(HERE)): sha256(p)
            for p in sorted(HERE.rglob("*.json"))
            if p.name != "manifest.json"
        },
    )


if __name__ == "__main__":
    package()
