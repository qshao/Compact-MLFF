"""Prepare direct-reciprocal training targets and enforce the original contact floor."""

from itertools import combinations_with_replacement

import numpy as np
import torch
from ion_model import graph
from torchpme import EwaldCalculator, InversePowerLawPotential

from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.study.storage import read, sha256, write

from ..auto_ewald import corrected
from ..auto_export import PACKAGE
from ..auto_physics import MODES, core_matrix, load
from ..auto_search import target, target_indices
from ..curve_data import HERE, SPEC, matrix, models
from ..robust_checks import moved
from .sample import BASE


def delta(a):
    x, c, z, *_ = graph(a, SPEC["mgcl2"])
    x.requires_grad_()
    model = models("mgcl2")[0]
    q = model.formal[z, None]
    args = (q, c, x, z.new_empty((0, 2)), x.new_empty(0))
    direct = EwaldCalculator(
        InversePowerLawPotential(1, smearing=1.0), lr_wavelength=1.0
    ).double()
    diff = 14.399645478 * ((direct(*args) - model.coulomb(*args)) * q).sum()
    return np.r_[diff.item(), -torch.autograd.grad(diff, x)[0].numpy().ravel()]


def contact_delta(a):
    d = a.get_all_distances(mic=True)
    z = a.numbers
    values = []
    for s, t in combinations_with_replacement(np.unique(z), 2):
        mask = (z[:, None] == s) & (z[None, :] == t) & (d > 0)
        i, j = np.unravel_index(np.where(mask, d, np.inf).argmin(), d.shape)
        for r in (1.55, 1.70, 1.82):
            b, u = moved(a, i, j, r)
            f = delta(b)[1:].reshape(-1, 3)
            values.append(float((f[j] - f[i]) @ u / 2))
    return values


def base(name):
    data, X, T, C = load(name)
    if name == "mgcl2":
        folder = BASE / "direct"
        parents = {}
        for i, a in enumerate(data):
            path = folder / (a.info["config_id"] + ".json")
            if not path.exists():
                write(path, delta(a).tolist())
            T[i, :, 3] -= read(path)
            if a.info["variant"] == "original":
                parents.setdefault(int(a.info["group_id"]), a)
        for seed, a in parents.items():
            path = folder / f"contact-{seed}.json"
            if not path.exists():
                write(path, contact_delta(a))
            C[seed][:, 705] += read(path)
    print(name, "base ready", flush=True)
    return data, X, T, np.concatenate(list(C.values()))


def model(name, family):
    if family == "automated":
        p = PACKAGE / f"{name}-fit.json"
        return read(p, read(PACKAGE / "static-files.json")[p.name])["fit"]
    prev = read(HERE / "refinement" / f"{name}.json")["parameters"]
    return {
        "system": name,
        "width": 702,
        "ridge": 1e-4,
        "mode": "local" if name == "nacl" else "three",
        "decay": 7.0,
        "amplitudes": [prev["core_scale"]] * 3,
    }


def additions(name, frames):
    if any(a.info["role"] != "train" for a in frames):
        raise ValueError("Cannot fit evaluation frames")
    X = []
    T = []
    for a in frames:
        D = matrix(name, a)
        y = np.r_[a.get_potential_energy(), a.get_forces().ravel()]
        X.append(D[:, :702])
        cols = np.zeros((len(y), len(MODES[name])))
        if name == "mgcl2":
            cols[:, 3] = y - D[:, 703] - D[:, 705] - delta(a)
        else:
            cols[:, 0] = y
        T.append(np.c_[cols, -core_matrix(name, a)])
    return np.stack(X), np.stack(T)


def refit(name, base_data, arms, dest):
    data, X, T, P = base_data
    extra = {key: additions(name, frames) for key, frames in arms.items()}
    for family in ("automated", "previous"):
        spec = model(name, family)
        width = spec["width"]
        if spec["mode"] != ("local" if name == "nacl" else "three"):
            raise ValueError("Unexpected frozen module")
        cols = target_indices(name, spec["mode"], spec["decay"])
        fixed = P[:, 702:][:, cols] @ np.r_[1.0, spec["amplitudes"]]
        for arm in ("baseline", "ordinary", "targeted"):
            A, B = X, T
            if arm in extra:
                x, t = extra[arm]
                A, B = np.concatenate([X, x]), np.concatenate([T, t])
            y = target(name, B, spec)
            w, b = contact_fit(A[:, :, :width], y, spec["ridge"], P[:, :width], fixed)
            fit = {**spec, "weights": w.tolist(), "offset": b / len(data[0])}
            for i, a in [(0, data[0]), (-1, arms.get(arm, data)[-1])]:
                e, f = corrected(name, fit, a)
                err = A[i, :, :width] @ w - y[i]
                err[0] += b
                np.testing.assert_allclose(
                    np.r_[e - a.get_potential_energy(), (f - a.get_forces()).ravel()],
                    err,
                    rtol=1e-5,
                    atol=1e-7,
                )
            write(
                dest / f"{family}-{arm}.json",
                {
                    "fit": fit,
                    "count": len(A),
                    "min_separation": float((P[:, :width] @ w + fixed).min()),
                    "source": sha256(__file__),
                },
            )
            print(name, family, arm, "frozen", flush=True)
