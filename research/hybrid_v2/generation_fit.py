"""Equal-label comparison on previously labeled training parents."""

import numpy as np
from ion_fit import data, regress
from ion_model import Ionic
from mixture_fit import fraction, regression

from .generate import OUT, SYSTEMS
from .salts_v2 import HERE, SPECS, batch, correction, read, score, sha256, write
from .salts_v2 import OUT as SALT_RUN


def subset(frames, plans, method):
    ids = set()
    for name in SYSTEMS:
        p = plans[name]
        times = p["half"][method]
        if len(set(times)) != 4 or not set(times) <= set(p["steps"]["existing"]):
            raise ValueError("Invalid budget")
        ids.update(f"{name}-{p['seed']}-{t}" for t in times)
    selected = [
        a
        for a in frames
        if a.info["system"] not in SYSTEMS
        or a.info["config_id"].rsplit("-", 1)[0] in ids
    ]
    if any(a.info["role"] != "train" for a in selected):
        raise ValueError("Training only")
    return selected


def fit(stage, train):
    if len(train) != {3: 24, 4: 8}[stage]:
        raise ValueError("Wrong training budget")
    model = Ionic(SPECS[stage])
    X, y = data(train, model, SALT_RUN / f"cache{stage}")
    if stage == 3:
        return {**regression(X, y, fraction(train), model.width, 0.01), "angular": True}
    if any(
        a.info["config_id"].rsplit("-", 1)[0] != b.info["config_id"].rsplit("-", 1)[0]
        for a, b in zip(train[::2], train[1::2], strict=True)
    ):
        raise ValueError("Broken training pair")
    target = y - np.stack([correction(a, 3) for a in train])
    w, b = regress(X, target, "formal", model.width, len(train[0]))[0.01, 0.0]
    return {
        "weights": w.tolist(),
        "offset": float(b),
        "response": 0.0,
        "ridge": 0.01,
        "arm": "formal",
        "angular": True,
        "induction": "three",
    }


def evaluate(records):
    results = {}
    for stage in SPECS:
        valid = batch(stage, "validation")
        for name in sorted({a.info["system"] for a in valid}):
            results[name] = {
                method: score(
                    stage, p["fit"], [a for a in valid if a.info["system"] == name]
                )
                for method, p in records[str(stage)].items()
            }
    return results


def run():
    sel = read(OUT / "selection.json")
    records = {}
    for stage in SPECS:
        records[str(stage)] = {}
        frames = batch(stage, "train")
        for method in ("global", "local"):
            train = subset(frames, sel["systems"], method)
            records[str(stage)][method] = {
                "fit": fit(stage, train),
                "ids": [a.info["config_id"] for a in train],
            }
    write(
        OUT / "freeze.json",
        {
            "fits": records,
            "selection": sha256(OUT / "selection.json"),
            "source": sha256(__file__),
            "model": sha256(HERE / "salts_v2.py"),
        },
    )
    write(
        OUT / "results.json",
        {"freeze": sha256(OUT / "freeze.json"), "metrics": evaluate(records)},
    )


if __name__ == "__main__":
    run()
