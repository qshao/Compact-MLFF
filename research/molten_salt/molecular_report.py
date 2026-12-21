"""Molecular screening reports: contact continuity, structural and force tails."""

import sys

import numpy as np
import torch

from liquid import trajectory
from salt_common import read, sha256, write
from solvent import source
from solvent_fit import LIQUIDS, Molecular, design
from stages_qe import INDEX, STUDY


def events(sites):
    # Durations from consecutive observed snapshots. Exclude episodes spanning
    # the observation boundaries and give both censoring counts separately.
    opened = {}
    complete = []
    left = len(sites[0])
    for i, ids in enumerate(sites):
        for x in set(opened) - ids:
            begin = opened.pop(x)
            if begin:
                complete.append((i - begin) * 25)
        for x in ids:
            opened.setdefault(x, i)
    return {
        "completed": len(complete),
        "left": left,
        "right": len(opened),
        "p50_p95_max_fs": np.percentile(complete, [50, 95, 100]).tolist()
        if complete
        else None,
    }


def structure(name, seed):
    _, _, rows, _ = trajectory(name, seed)
    rows = rows[400:]
    _, _, _, top = source(name, seed)
    sites = [set(map(tuple, r["motifs"]["hb"])) for r in rows]
    out = {
        "contact_episodes": events(sites),
        "hb_mean": float(np.mean([len(s) for s in sites])),
        "min_counterion_A": np.percentile(
            [r["motifs"]["min_ion"] for r in rows], [0, 50, 100]
        ).tolist(),
        "cation_dihedral_counts_30deg": np.histogram(
            np.array([r["motifs"]["torsions"] for r in rows]), np.arange(0, 361, 30)
        )[0].tolist(),
    }
    if name == "reline":
        for z in (8, 17):
            mask = [{x for x in s if top.z[x[2]] == z} for s in sites]
            out[str(z)] = {
                "episodes": events(mask),
                "mean": float(np.mean([len(s) for s in mask])),
            }
        x = np.array([r["x"] for r in rows])
        v = x[:, 90::8] - x[:, 89::8]
        d = x[:, None, 84:88] - x[:, 89::8, None, :]
        for a in (v, d):
            a -= top.L * np.rint(a / top.L)
        j = np.linalg.norm(d, axis=3).argmin(2)
        w = np.take_along_axis(d, j[..., None, None], axis=2).squeeze(2)
        cosine = (v * w).sum(2) / (
            np.linalg.norm(v, axis=2) * np.linalg.norm(w, axis=2)
        )
        out["urea_CO_to_nearest_Cl_cosine_hist"] = np.histogram(
            cosine, np.linspace(-1, 1, 11)
        )[0].tolist()
    return out


def report(stage):
    root = STUDY / f"ms{stage}"
    val = read(root / "validation.json")
    fits = read(root / "freeze.json")["models"]
    out = {}
    for name in ("reline",) if stage == 5 else LIQUIDS:
        _, _, frames, top = design(name, "validation")
        model = Molecular(frames[0], source(name, 9500 + INDEX[name])[2])
        arms = {}
        for k, m in val[name].items():
            w = fits[k]["weights"]
            model.w.zero_()
            model.w[: len(w)] = torch.tensor(w, dtype=torch.float64)
            worst = []
            for a in frames:
                f = model.predict(a)[1]
                g = a.get_forces()
                d = np.linalg.norm(f - g, axis=1)
                i = int(d.argmax())
                j = int(
                    np.where(top.inter[i], top.check(a.positions)[i], np.inf).argmin()
                )
                worst.append(
                    {
                        "id": a.info["config_id"],
                        "site": i,
                        "species": a[i].symbol,
                        "neighbor": a[j].symbol,
                        "contact_A": float(a.get_distance(i, j, mic=True)),
                        "error": float(d[i]),
                        "predicted": f[i].tolist(),
                        "qe": g[i].tolist(),
                    }
                )
            np.testing.assert_allclose(
                max(v["error"] for v in worst), m["all"]["max"], atol=1e-7
            )
            good = (
                m["energy_meV_atom"] <= 5
                and m["all"]["rmse"] <= 0.1
                and m["all"]["p95"] <= 0.35
                and m["all"]["max"] <= 0.8
            )
            arms[k] = {"passed": good, "worst": worst}
        out[name] = {
            "arms": arms,
            "structures": {
                str(offset + INDEX[name]): structure(name, offset + INDEX[name])
                for offset in (9400, 9500)
            },
        }
    write(
        root / "decision.json",
        {"results": out, "validation": sha256(root / "validation.json")},
    )
    print(
        {
            name: {k: v["passed"] for k, v in entry["arms"].items()}
            for name, entry in out.items()
        }
    )


if __name__ == "__main__":
    report(int(sys.argv[-1]))
