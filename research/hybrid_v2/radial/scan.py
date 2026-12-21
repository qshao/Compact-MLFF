"""Direct excluded-melt force scans with fixed radial models."""

import sys
from itertools import product

import numpy as np
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from ..robust_checks import moved
from ..routing.fit import geometries
from . import model
from .design import OUT, plan, radial


def run(gpu, kind):
    folder = OUT / kind
    results = read(folder / "results.json")
    data = train("mgcl2")
    p = read(plan.ROUTING / "protocol.json")
    if p["ids"] != [a.info["config_id"] for a in data]:
        raise ValueError("Frame order")
    write(
        folder / "scan-plan.json",
        {
            "source": sha256(__file__),
            "model": sha256(model.__file__),
            "results": sha256(folder / "results.json"),
            "gpu": gpu,
        },
    )
    records = []
    with lease(gpu):
        for mode, index in product(radial.WIDTH, p["parents"]):
            a = data[index]
            k = p["split"][index]
            path = folder / f"fold-{k}-{mode}.json"
            info = results[mode]["folds"][k]
            if (
                int(a.info["group_id"]) not in info["held"]
                or sha256(path) != info["model"]
            ):
                raise ValueError("Leakage")
            file = folder / f"scan-{mode}-{index}.json"
            if not file.exists():
                calc = model.RadialHybrid(path, "cuda")
                values = []
                for _, (i, j, u) in geometries([a], [0])[1::3]:
                    forces = []
                    for r in np.arange(145, 211, 5) / 100:
                        b, _ = moved(a, i, j, r)
                        b.info.clear()
                        b.calc = calc
                        f = b.get_forces()
                        forces.append(float((f[j] - f[i]) @ u / 2))
                    values.append(
                        {
                            "parent": a.info["config_id"],
                            "mode": mode,
                            "pair": a[i].symbol + a[j].symbol,
                            "forces": forces,
                            "rise": float(np.diff(forces[:8]).max()),
                        }
                    )
                write(file, values)
            records.extend(read(file))
    write(folder / "scan.json", records)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
