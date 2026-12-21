"""Fit the conservative neighborhood model using only training groups in each fold."""

import time

import numpy as np
import torch

from compact_mlff.evaluation.landscape import displacements, landscape
from compact_mlff.evaluation.liquid import check_limits
from compact_mlff.physics import benefit
from compact_mlff.physics import neighborhood as nb
from compact_mlff.study.storage import read, sha256, write

from ..landscape.assemble import POINT
from ..routing.prepare import fetch as original
from ..routing.score import profile
from .fit import BASE, BUDGETS, OUT, fetch, gain, light_error, train


def run():
    while not (OUT / "response-4.json").exists():
        time.sleep(5)
    protocol = read(BASE / "protocol.json", read(OUT / "protocol.json")["archive"])
    spec = protocol["spec"]
    split = np.array(protocol["split"])
    groups = np.array(protocol["groups"])
    settings = read(OUT / "routers.json")["settings"]
    data = train("mgcl2")
    sites = np.array([a.info["site"] for a in data[::2]])
    z = np.stack([a.numbers for a in data])
    dx = displacements(data)
    with original("design") as r:
        X, y, P, c, keys = [r[k] for k in ("X", "y", "P", "c", "keys")]
    with fetch("probes") as r:
        design = r["x"]
        gains = gain(light_error(split, 4), r["forces"], r["domain"], r["shell"])

    def measure(err, test):
        m = landscape(
            err[test, 1:].reshape(test.sum(), 96, 3), dx[test[::2]], sites[test[::2]]
        )
        m.pop("stiffness_errors")
        m["energy_meV_atom"] = float(1000 * np.mean(err[test, 0] ** 2) ** 0.5 / 96)
        return m

    report = {b: {"folds": []} for b in BUDGETS}
    errors = {b: np.full_like(y, np.nan) for b in BUDGETS}
    active = {b: np.zeros_like(z, bool) for b in BUDGETS}
    selected = {b: np.zeros_like(gains, bool) for b in BUDGETS}
    for outer, reg in enumerate(settings):
        test = split == outer
        if reg["train"] != np.flatnonzero(~test).tolist() or set(groups[test]) & set(
            groups[~test]
        ):
            raise ValueError("Wrong fold")
        probes = np.isin(keys, groups[~test])
        with fetch(f"response-{outer}") as r:
            v, gates = r["v"], r["gates"][: len(data)]
        delta = v[: len(data)]
        contact = v[len(data) :, 0]
        W, B, rows = profile(
            X[~test],
            y[~test],
            P[probes],
            c[probes],
            delta[~test],
            contact[probes],
            spec["ridge"],
        )
        s = nb.center_scores(torch.from_numpy(design), reg["reg"]).numpy()
        for j, b in enumerate(BUDGETS):
            k = min((2 * j, 2 * j + 1), key=lambda i: rows[i]["objective"])
            amp = rows[k]["amplitude"]
            route = {
                "threshold": reg["thresholds"][str(b)],
                "width": reg["widths"][k % 2],
                "amplitude": amp,
                "budget": b,
            }
            w, bias = W[:, k + 1], B[k + 1]
            if outer == 4:
                write(
                    OUT / f"model-{b}.json",
                    {
                        "route": route,
                        "reg": reg["reg"],
                        "kernel": sha256(nb.__file__),
                        "features": sha256(benefit.__file__),
                        "fit": {
                            **spec,
                            "mode": "formal",
                            "weights": w.tolist(),
                            "offset": float(bias / 96),
                        },
                        "choices": rows[2 * j : 2 * j + 2],
                        "source": sha256(__file__),
                    },
                )
                continue
            d = errors[b]
            d[test] = X[test] @ w - y[test] + amp * delta[test, :, k]
            d[test, 0] += bias
            active[b][test] = (gates[test, k] > 0) & (amp > 0)
            selected[b][test] = (s[test] > route["threshold"]) & (amp > 0)
            report[b]["folds"].append(
                {
                    "held": np.unique(groups[test]).tolist(),
                    "route": route,
                    "choices": rows[2 * j : 2 * j + 2],
                    "active": float(active[b][test].mean()),
                    "metrics": measure(d, test),
                }
            )
        print("Fitted", outer, flush=True)
    for b in BUDGETS:
        mask = active[b]
        sel = selected[b]
        d = errors[b]
        m = measure(d, np.ones(len(data), bool))
        norm = np.linalg.norm(d[:, 1:].reshape(len(data), 96, 3), axis=-1)
        i, j = np.unravel_index(norm.argmax(), norm.shape)
        t = protocol["ids"].index("mgcl2-9207-13450-outer")
        report[b].update(
            all=m,
            gates=check_limits(m, POINT),
            active=float(mask.mean()),
            Mg=float(mask[z == 12].mean()),
            Cl=float(mask[z == 17].mean()),
            active_range=[int(mask.sum(1).min()), int(mask.sum(1).max())],
            empty=int((mask.sum(1) == 0).sum()),
            centers=float(sel.mean()),
            worst=[protocol["ids"][i], int(j)],
            contact_errors=norm[t, [42, 62]].tolist(),
            contact_active=mask[t, [42, 62]].tolist(),
            selected_gain=float(gains[sel].mean()) if sel.any() else None,
            random_gain=float(np.average(gains.mean(1), weights=sel.sum(1)))
            if sel.any()
            else None,
            positive_fraction=float((gains[sel] > 0).mean()) if sel.any() else None,
            model=sha256(OUT / f"model-{b}.json"),
        )
        print(b, m, flush=True)
    write(OUT / "results.json", {str(k): v for k, v in report.items()})


if __name__ == "__main__":
    run()
