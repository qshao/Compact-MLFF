"""Post-freeze solver parity on independent geometries, without reading DFT labels."""

import sys

import torch
from ion_model import graph
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from . import coarse, engine
from .fit import model_path
from .plan import OUT, atoms


def run(gpu, tag):
    files = read(OUT / "predicted.json")
    geometries = read(OUT / "evaluation.json")
    frozen = read(OUT / "freeze.json", geometries["freeze"])
    name = frozen["primary"]
    model = model_path(name)
    raw = read(OUT / "predictions" / f"{name}.json", files["records"][name])
    if raw["evaluation"] != sha256(OUT / "evaluation.json") or raw["model"] != sha256(
        model
    ):
        raise ValueError("Invalid comparison")
    pilot = read(OUT / "coarse" / tag / "results.json")
    resolution = pilot["selected"]
    it = pilot["sizes"]["32"][resolution]["iterations"]
    records = []
    with lease(gpu):
        base = engine.Hybrid(model, atoms(geometries["rows"][0]), 32)
        operator = coarse.Coarse(base, int(resolution), it)
        for n, (row, reference) in enumerate(
            zip(geometries["rows"], raw["values"], strict=True)
        ):
            a = atoms(row)
            x, c, z, *edges = graph(a, engine.MG, cutoff=6.3, device="cuda")
            if not torch.equal(c, base.cell) or not torch.equal(z, base.z):
                raise ValueError("Layout changed")

            def evaluate(points, edges=edges):
                return base.predict(points, edges, operator, base.steps)

            e, f, _, res = evaluate(x)
            # Direction is local to the Mg pair in both routine and compressed cases.
            u = x.new_zeros(x.shape)
            i, j = row["pair"]
            u[i] = x.new_tensor(row["radial"]) * -0.5
            u[j] = -u[i]
            h = 1e-4
            em, _, _, rm = evaluate(x - h * u)
            ep, _, _, rp = evaluate(x + h * u)
            fd = float(((f * u).sum() - (em - ep) / (2 * h)).abs())
            shift = x.new_tensor([0.17 * (n + 1), -0.22, 0.37])
            moved_energy, moved_force, _, rs = evaluate(x + shift)
            de = abs(float(e) - reference[0]) / len(a)
            df = float((f - x.new_tensor(reference[1:]).view(-1, 3)).norm(dim=1).max())
            dt = float((moved_force - f).norm(dim=1).max())
            ds = abs(float(moved_energy - e)) / len(a)
            residual = max(map(float, (res, rm, rp, rs)))
            records.append(
                {
                    "id": row["id"],
                    "energy_per_atom": de,
                    "force": df,
                    "derivative": fd,
                    "translation_force": dt,
                    "translation_energy_per_atom": ds,
                    "residual": residual,
                    "net": float(f.sum(0).norm()),
                    "passed": max(de, ds) < 1e-7
                    and max(df, dt) < 1e-5
                    and fd < 1e-4
                    and residual < 1e-9,
                }
            )
    maxima = {
        k: max(r[k] for r in records) for k in records[0] if k not in ("id", "passed")
    }
    print(maxima, flush=True)
    write(
        OUT / "coarse" / tag / "numerics.json",
        {
            "code": sha256(__file__),
            "solver": sha256(coarse.__file__),
            "predictions": files["records"][name],
            "records": records,
            "maxima": maxima,
            "gpu": gpu,
            "passed": all(r["passed"] for r in records),
        },
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
