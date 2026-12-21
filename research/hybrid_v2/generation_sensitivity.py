"""Post hoc Mg subset sensitivity. No model or subset selection."""

from itertools import product

import numpy as np
from ion_fit import data, regress
from ion_model import Ionic

from .generate import OUT
from .salts_v2 import MG, batch, correction, read, score, sha256, write
from .salts_v2 import OUT as SALT_RUN


def run():
    plan = read(OUT / "selection.json")["systems"]["mgcl2"]
    train = batch(4, "train")
    valid = batch(4, "validation")
    times = np.array([int(a.info["config_id"].split("-")[-2]) for a in train])
    other = set(times) - {12500, 17500}
    model = Ionic(MG)
    X, y = data(train, model, SALT_RUN / "cache4")
    target = y - np.stack([correction(a, 3) for a in train])
    rows = []
    for i, j in product(
        sorted(t for t in other if t < 15000), sorted(t for t in other if t >= 15000)
    ):
        steps = [12500, 17500, int(i), int(j)]
        if np.diff(sorted(steps)).min() < 500:
            continue
        mask = np.isin(times, steps)
        w, b = regress(X[mask], target[mask], "formal", model.width, len(train[0]))[
            0.01, 0.0
        ]
        fit = {
            "weights": w.tolist(),
            "offset": float(b),
            "arm": "formal",
            "response": 0.0,
            "angular": True,
            "induction": "three",
        }
        v = score(4, fit, valid)
        rows.append(
            {
                "steps": steps,
                "methods": [k for k, v in plan["half"].items() if v == steps],
                **v["all"],
                "paired": v["pair_vector_rmse"],
            }
        )
    write(
        OUT / "sensitivity.json",
        {
            "selection": sha256(OUT / "selection.json"),
            "source": sha256(__file__),
            "rows": rows,
        },
    )
    for k in ["rmse", "max", "paired"]:
        values = [v[k] for v in rows]
        print(
            k,
            len(values),
            np.median(values),
            [
                (v["methods"], sorted(values).index(v[k]) + 1)
                for v in rows
                if v["methods"]
            ],
        )


if __name__ == "__main__":
    run()
