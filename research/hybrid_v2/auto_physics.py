"""Differentiable binary-salt terms, projection inputs and contact screens."""

import sys
from itertools import combinations_with_replacement

import numpy as np
import torch
from ion_model import graph, smooth
from polarization import Induction

from compact_mlff.study.storage import read, sha256, write

from .curve_data import OUT, SPEC, arrays, models, tag, train
from .robust_checks import moved
from .salts_v2 import induce

ROOT = OUT.parent / "auto-001"
DECAY = (6.0, 7.0, 8.0)
MODES = {"nacl": ("local", "formal"), "mgcl2": ("local", "formal", "direct", "three")}


def cores(g, model, decays):
    x, c, z, i, j, s = g
    r = (x[j] - x[i] + s @ c).norm(dim=1)
    u = model.radii[z[i]] + model.radii[z[j]] - 0.25 - r
    v = (
        0.5
        * torch.exp(u[:, None] * r.new_tensor(decays))
        * smooth(r, 3.4, 4.5)[:, None]
    )
    return v.new_zeros((3, len(decays))).index_add(0, z[i] + z[j], v).T.flatten()


def columns(name, g, modes, width, decays):
    x, c, z, i, j, _ = g
    model, extra = models(name)
    f, _, _, r = model.local(*g)
    if width == 702:
        f = torch.cat((f, extra.local(*g)[0][42:]))
    if len(f) != width or not set(modes) <= set(MODES[name]):
        raise ValueError("Unsupported basis or physical module")
    e = {"local": x.new_zeros(())}
    if set(modes) - {"local"}:
        e["formal"] = model.electro(x, c, z, i, j, r, model.formal[z])
    for key in set(modes) & {"direct", "three"}:
        e[key] = e["formal"] + induce(
            Induction(c, limit=10), x, z, 3 if key == "three" else 0
        )
    return torch.cat((f, torch.stack([e[m] for m in modes]), cores(g, model, decays)))


def energy(name, fit, g):
    m = fit["mode"]
    if fit["system"] != name or m not in MODES[name] or fit["decay"] not in DECAY:
        raise ValueError("Mismatched fit")
    v = columns(name, g, [m], len(fit["weights"]), [fit["decay"]])
    return v @ v.new_tensor([*fit["weights"], 1.0, *fit["amplitudes"]])


def predict(name, fit, a):
    g = graph(a, SPEC[name])
    x = g[0].requires_grad_()
    e = energy(name, fit, g)
    return e.item() + len(a) * fit["offset"], -torch.autograd.grad(e, x)[0].numpy()


def core_matrix(name, a):
    g = graph(a, SPEC[name])
    x = g[0].requires_grad_()
    e = cores(g, models(name)[0], DECAY)
    grad = torch.autograd.grad(
        e, x, torch.eye(len(e), dtype=e.dtype), is_grads_batched=True
    )[0]
    return torch.cat([e.detach()[None], -grad.flatten(1).T]).numpy()


def probes(name, a):
    d = a.get_all_distances(mic=True)
    z = a.numbers
    rows = []
    h = 1e-5
    for s, t in combinations_with_replacement(np.unique(z), 2):
        i, j = np.unravel_index(
            np.where(
                (z[:, None] == s) & (z[None, :] == t) & (d > 0), d, np.inf
            ).argmin(),
            d.shape,
        )
        for r in (1.55, 1.70, 1.82):
            v = [
                columns(
                    name,
                    graph(moved(a, i, j, r + k * h)[0], SPEC[name]),
                    MODES[name],
                    702,
                    DECAY,
                ).numpy()
                for k in (-1, 1)
            ]
            rows.append((v[0] - v[1]) / (2 * h))
    return np.stack(rows)


def prepare(name):
    data = train(name)
    folder = ROOT / name
    plan = {
        "code": sha256(__file__),
        "tag": tag(name),
        "ids": [a.info["config_id"] for a in data],
    }
    write(folder / "inputs.json", plan)
    D, _ = arrays(name, data)
    groups = {}
    for a in data:
        if a.info["variant"] == "original":
            groups.setdefault(int(a.info["group_id"]), a)
    for group, a in groups.items():
        path = folder / "probes" / f"{group}.json"
        if not path.exists():
            write(path, {"id": a.info["config_id"], "rows": probes(name, a).tolist()})
    K = np.stack([core_matrix(name, a) for a in data])
    np.testing.assert_allclose(K[:, :, 3:6].sum(-1), D[:, :, 702], atol=1e-8, rtol=1e-8)
    path = folder / "cores.npy"
    if not path.exists():
        tmp = folder / "temp.npy"
        np.save(tmp, K)
        tmp.replace(path)
    np.testing.assert_array_equal(K, np.load(path))
    write(
        folder / "ready.json",
        {
            "inputs": sha256(folder / "inputs.json"),
            "cores": sha256(path),
            "probes": {str(i): sha256(folder / "probes" / f"{i}.json") for i in groups},
        },
    )
    print(name, len(groups), "probe sets verified", flush=True)


def load(name):
    data = train(name)
    folder = ROOT / name
    rec = read(folder / "ready.json")
    plan = read(folder / "inputs.json", rec["inputs"])
    if (
        plan
        != {
            "code": sha256(__file__),
            "tag": tag(name),
            "ids": [a.info["config_id"] for a in data],
        }
        or sha256(folder / "cores.npy") != rec["cores"]
    ):
        raise ValueError("Changed projection inputs")
    C = {
        int(i): np.array(read(folder / "probes" / f"{i}.json", h)["rows"])
        for i, h in rec["probes"].items()
    }
    D, Y = arrays(name, data)
    physical = [np.zeros_like(Y), D[:, :, 703]]
    if name == "mgcl2":
        physical.extend([D[:, :, 703] + D[:, :, j] for j in (704, 705)])
    return (
        data,
        D[:, :, :702],
        np.concatenate(
            (
                Y[:, :, None] - np.stack(physical, axis=-1),
                -np.load(folder / "cores.npy"),
            ),
            axis=-1,
        ),
        C,
    )


if __name__ == "__main__":
    prepare(sys.argv[1])
