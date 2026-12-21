"""Post-hoc single-shell response analysis with the held-out light weights frozen."""

import numpy as np
import torch

from compact_mlff.physics import neighborhood as nb
from compact_mlff.study.storage import read, write

from .fit import BASE, BUDGETS, OUT, fetch, gain, light_error, train


def run():
    protocol = read(BASE / "protocol.json")
    split = np.array(protocol["split"])
    baseline = light_error(split, 4)
    data = train("mgcl2")
    index = protocol["ids"].index("mgcl2-9207-13450-outer")
    centers = np.flatnonzero(data[index].numbers == 12)
    settings = read(OUT / "routers.json")["settings"]
    summary = read(OUT / "results.json")
    with fetch("probes") as r:
        x, shell, d, domain = [r[k] for k in ("x", "shell", "forces", "domain")]
    gains = gain(baseline, d, domain, shell)
    pair = [42, 62]
    errors = np.linalg.norm(baseline[index] + d[index], axis=-1)
    covering = (shell[index][:, pair] > 0).all(1)
    best = int(np.argmin(np.where(covering, errors[:, pair].max(1), np.inf)))
    if not covering[best]:
        raise ValueError("Uncovered pair")
    result = {
        "single_contact": {
            "base": np.linalg.norm(baseline[index, pair], axis=1).tolist(),
            "covering_centers": centers[covering].tolist(),
            "best": int(centers[best]),
            "errors": errors[best, pair].tolist(),
        }
    }
    for b in BUDGETS:
        selected = np.zeros_like(gains, bool)
        gate = np.zeros_like(baseline[:, :, 0])
        for f in range(4):
            mask = split == f
            policy = summary[str(b)]["folds"][f]["route"]
            scores = nb.center_scores(
                torch.from_numpy(x[mask]), settings[f]["reg"]
            ).numpy()
            selected[mask] = (scores > policy["threshold"]) & (policy["amplitude"] > 0)
            k = 2 * BUDGETS.index(b) + settings[f]["widths"].index(policy["width"])
            with fetch(f"response-{f}") as r:
                gate[mask] = r["gates"][: len(split), k][mask] * (
                    policy["amplitude"] > 0
                )
        np.testing.assert_allclose(
            gains[selected].mean(), summary[str(b)]["selected_gain"]
        )
        n = selected.sum(1)
        best_mask = np.arange(gains.shape[1])[None, :] < n[:, None]
        result[str(b)] = {
            "best_same_count_mean_gain": float(
                np.sort(gains, axis=1)[:, ::-1][best_mask].mean()
            ),
            "selected_mean_gate": float(gate[gate > 0].mean()),
            "contact_gates": gate[index, pair].tolist(),
            "contact_selected_centers": centers[selected[index]].tolist(),
            "pair_fully_on": bool(np.all(gate[index, pair] > 0.999)),
        }
    write(OUT / "diagnosis.json", result)
    print(result)


if __name__ == "__main__":
    run()
