"""Small-cell reference check for formal-charge mesh interpolation error."""

import numpy as np
import torch
from ion_model import graph
from torchpme import EwaldCalculator, InversePowerLawPotential

from compact_mlff.study.storage import read, sha256, write

from .auto_physics import energy, predict
from .curve_data import HERE, SPEC, models


def corrected(name, fit, a, wavelength=1.0):
    """Replace only the formal reciprocal energy before differentiating."""
    if fit["mode"] == "local":
        return predict(name, fit, a)
    g = graph(a, SPEC[name])
    x, c, z, *_ = g
    x.requires_grad_()
    model = models(name)[0]
    q = model.formal[z, None]
    args = (q, c, x, z.new_empty((0, 2)), x.new_empty(0))
    direct = EwaldCalculator(
        InversePowerLawPotential(1, smearing=1.0), lr_wavelength=wavelength
    ).double()
    correction = 14.399645478 * ((direct(*args) - model.coulomb(*args)) * q).sum()
    e = energy(name, fit, g) + correction
    return e.item() + fit["offset"] * len(a), -torch.autograd.grad(e, x)[0].numpy()


def audit():
    from ase.io import read as load_xyz

    folder = HERE / "automated"
    path = folder / "mgcl2-fit.json"
    fit = read(path)["fit"]
    frames = load_xyz(folder / "mgcl2-candidates.extxyz", ":")
    rows = []
    for a in frames:
        e, f = predict("mgcl2", fit, a)
        direct, d = corrected("mgcl2", fit, a)
        fine, t = corrected("mgcl2", fit, a, 0.9)
        moved = a.copy()
        moved.positions += [0.137, 0.287, -0.076]
        shifted, s = corrected("mgcl2", fit, moved)
        row = {
            "id": a.info["config_id"],
            "net_mesh": float(np.linalg.norm(f.sum(0))),
            "net_direct": float(np.linalg.norm(d.sum(0))),
            "delta_max": float(abs(f - d).max()),
            "delta_meV_atom": float(abs(e - direct) * 1000 / len(a)),
            "finer_max": float(abs(d - t).max()),
            "finer_energy": abs(fine - direct),
            "translation_force": float(abs(s - d).max()),
            "translation_energy": abs(shifted - direct),
        }
        if (
            max(row["translation_force"], row["translation_energy"], row["net_direct"])
            > 1e-7
            or row["finer_max"] > 1e-4
        ):
            raise ValueError(row)
        rows.append(row)
        print(row, flush=True)
    write(
        folder / "reciprocal.json",
        {
            "source": sha256(__file__),
            "model": sha256(path),
            "candidates": sha256(folder / "mgcl2-candidates.extxyz"),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    audit()
