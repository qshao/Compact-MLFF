import numpy as np
import pytest
import torch
from ion_fit import base
from ion_model import graph

from .model import Hybrid
from .pilot import ARMS, HERE, PRIOR, contacts, designs, frames, read, sha256


def test_forbidden_split():
    with pytest.raises(KeyError):
        frames("test")


def test_contact_switch():
    for d in [2.0, 2.55]:
        x = torch.tensor(
            [d - 1e-7, d, d + 1e-7], dtype=torch.float64, requires_grad=True
        )
        from ion_model import smooth

        energy = (
            PRIOR.amplitude
            * torch.exp(PRIOR.decay * (PRIOR.onset - x))
            * smooth(x, PRIOR.onset, PRIOR.cutoff)
        )
        derivative = torch.autograd.grad(energy.sum(), x, create_graph=True)[0]
        curvature = torch.autograd.grad(derivative.sum(), x)[0]
        for v in (energy, derivative, curvature):
            assert (v.max() - v.min()).item() < 1e-4


def test_runtime(tmp_path, monkeypatch):
    from . import pilot

    monkeypatch.setattr(pilot, "OUT", tmp_path)
    report = read(HERE / "results.json")
    freeze = read(HERE / "freeze.json", report["freeze"])
    for p in [HERE / "pilot.py", HERE / "model.py", HERE / "train_contacts.json"]:
        assert sha256(p) == freeze["sources"][p.name]
    a = next(contacts(frames("train"), "train"))[0]
    g = graph(a)
    for name, m, X, _ in designs([a]):
        fit = freeze["fits"]["targeted"][name]
        model = Hybrid(m, fit)
        ref = (
            base(X, fit["arm"], fit["response"])[0]
            + X[0, :, : len(fit["weights"])] @ fit["weights"]
        )
        ref[0] += len(a) * fit["offset"]
        e, f = model.predict(g)
        np.testing.assert_allclose(
            np.r_[e.item(), f.numpy().ravel()], ref, atol=1e-8, rtol=0
        )
        h = 1e-5
        energies = []
        for sign in [-1, 1]:
            x = g[0].clone()
            x[0, 0] += sign * h
            energies.append(model(x, *g[1:]).item())
        assert abs((energies[1] - energies[0]) / (2 * h) + f[0, 0].item()) < 1e-5
        if m.electrostatics == "adaptive":
            dq = model.local(*g)[2]
            assert abs((model.formal[g[2]] + model.response * dq).sum()) < 1e-10


def test_local_symmetry():
    name = "angular_local_guard"
    model = Hybrid(ARMS[name], read(HERE / "freeze.json")["fits"]["ordinary"][name])
    a = next(contacts(frames("train"), "train"))[0]
    e, f = model.predict(graph(a))
    b = a[::-1]
    b.rotate(34, "z", rotate_cell=True)
    b.translate([1, 2, 3])
    e2, f2 = model.predict(graph(b))
    torch.testing.assert_close(e, e2, rtol=0, atol=1e-8)
    torch.testing.assert_close(
        f.flip(0) @ torch.tensor(np.linalg.solve(a.cell.array, b.cell.array)),
        f2,
        rtol=0,
        atol=1e-8,
    )
