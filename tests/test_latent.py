"""Synthetic numerical fixtures only, never scientific labels."""

import numpy as np
import pytest
from ase.build import molecule
from scipy.special import gammainc

torch = pytest.importorskip("torch")
pytest.importorskip("torchpme")
from compact_mlff.latent import Config, LatentCalculator, LatentWater


def water():
    a = molecule("H2O")
    a.set_cell([[7.0, 0, 0], [0.3, 7.3, 0], [0, 0.5, 7.1]])
    a.center()
    a.positions[1, 1] += 0.1
    a.pbc = True
    return a


def calc(solver="ewald"):
    torch.manual_seed(44)
    return LatentCalculator(LatentWater(Config(solver=solver)))


@pytest.mark.parametrize("solver", ["ewald", "pme", "finite"])
def test_conservative(solver):
    a = water()
    a.calc = calc(solver)
    f = a.get_forces()
    s = a.get_stress(voigt=False)
    for h in [1e-4, 1e-5]:
        e = []
        w = []
        for sign in (1, -1):
            b = a.copy()
            b.calc = a.calc
            b.positions[1, 1] += sign * h
            e.append(b.get_potential_energy())
            b = a.copy()
            b.calc = a.calc
            strain = np.eye(3)
            strain[0, 1] = strain[1, 0] = sign * h / 2
            b.set_cell(a.cell.array @ strain, scale_atoms=True)
            w.append(b.get_potential_energy())
        assert abs((e[0] - e[1]) / (2 * h) + f[1, 1]) < 2e-6
        assert abs((w[0] - w[1]) / (2 * h * a.get_volume()) - s[0, 1]) < 1e-7


def test_periodic_dispersion():
    a = water()
    d = np.array([[1.0, 0.2], [0.3, 0.6], [0.7, 0.9]])
    images = np.indices((25,) * 3).reshape(3, -1).T - 12
    delta = a.positions[:, None] - a.positions[None, :]
    r = np.linalg.norm(delta[:, :, None] + images @ a.cell.array, axis=-1)
    r[r == 0] = np.inf
    expected = -0.5 * np.sum(
        (d @ d.T) * np.sum(gammainc(3, 0.5 * (r / 1.25) ** 2) / r**6, axis=-1)
    )
    for name, tol in [("ewald", 1e-7), ("pme", 2e-6)]:
        model = calc(name).model
        actual = model.reciprocal(
            "dispersion",
            torch.tensor(d),
            torch.tensor(a.cell.array),
            torch.tensor(a.positions),
        )
        assert actual.item() == pytest.approx(expected, abs=tol)


def test_invariance():
    a = water()
    a.calc = calc()
    e = a.get_potential_energy()
    f = a.get_forces()
    b = a[[2, 0, 1]]
    b.calc = a.calc
    rot = np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]])
    b.positions[1] += b.cell[2]
    b.positions[:] = b.positions @ rot + 2
    b.cell = b.cell.array @ rot
    assert b.get_potential_energy() == pytest.approx(e, abs=1e-10, rel=0)
    assert np.max(abs(b.get_forces() - f[[2, 0, 1]] @ rot)) < 1e-9
    assert np.linalg.norm(f.sum(0)) < 1e-10


def test_domain():
    for change in ("pbc", "charge", "contact"):
        a = water()
        a.calc = calc()
        if change == "pbc":
            a.pbc = False
        if change == "charge":
            a.info["charge"] = 1
        if change == "contact":
            a.positions[1] = a.positions[0]
        with pytest.raises(ValueError):
            a.get_forces()


def test_channel_gradients():
    model = calc("pme").model
    from compact_mlff.latent import graph

    g = graph(water(), model.config)
    e, f, _ = model.predict(g, training=True)
    (e.square() + f.square().mean()).backward()
    for head in [
        model.energy,
        model.charge,
        model.dispersion,
        model.repulsion,
        model.encoder[0],
    ]:
        assert torch.isfinite(head.weight.grad).all() and head.weight.grad.norm() > 0


def test_split_guard(tmp_path):
    from compact_mlff.latent.experiment import inputs

    (tmp_path / "dataset_manifest.json").write_text(
        '{"splits":{"train":["x"],"valid":["y"],"test":["x"]}}'
    )
    with pytest.raises(ValueError, match="leakage"):
        inputs(tmp_path, 1, 1)


def test_interaction_outside_local_cutoff():
    from compact_mlff.latent import graph

    a = water()
    a.cell = 22 * np.eye(3)
    b = a.copy()
    b.translate([7, 0, 0])
    a += b
    model = calc().model
    energies = []
    for separation_change in [0.0, 1.0]:
        a.positions[3:, 0] += separation_change
        g = graph(a, model.config)
        parts = model(*g)
        energies.append({key: float(value.detach()) for key, value in parts.items()})
    for key in ["local", "repulsion"]:
        assert abs(energies[0][key] - energies[1][key]) < 1.0e-12
    assert energies[0]["dispersion"] < energies[1]["dispersion"] - 1.0e-7


def test_finite_cutoff_matches_direct_pairs():
    from compact_mlff.latent import graph

    a = water()
    a.cell = np.eye(3) * 18
    model = calc("finite").model
    with torch.no_grad():
        model.dispersion.weight.zero_()
        model.dispersion.bias.zero_()
    r = a.get_all_distances()[np.triu_indices(3, k=1)]
    expected = -(np.log(2) ** 2) * np.sum(gammainc(3, 0.5 * (r / 1.25) ** 2) / r**6)
    actual = model(*graph(a, model.config))["dispersion"]
    assert actual.item() == pytest.approx(expected, abs=1e-12, rel=0)


def test_restore_and_gauge(tmp_path):
    from dataclasses import asdict

    from compact_mlff.latent.experiment import load_calculator

    a = water()
    calculator = calc("pme")
    model = calculator.model
    path = tmp_path / "model.pt"
    torch.save(
        dict(config=asdict(model.config), weights=model.state_dict(), offset=-2.0), path
    )
    restored = load_calculator(path)
    assert restored.get_potential_energy(a) == pytest.approx(
        calculator.get_potential_energy(a) - 6, abs=1.0e-10
    )
    np.testing.assert_allclose(
        restored.get_forces(a), calculator.get_forces(a), atol=1.0e-10
    )


@pytest.mark.parametrize("precision", ["fp32", "neural32", "mesh32"])
def test_precision(tmp_path, precision):
    from dataclasses import asdict

    from compact_mlff.latent.experiment import load_calculator

    a = water()
    ref = calc("pme")
    path = tmp_path / "model.pt"
    torch.save(
        dict(
            weights=ref.model.state_dict(),
            config=asdict(ref.model.config),
            offset=-156.0,
        ),
        path,
    )
    ref = load_calculator(path)
    other = load_calculator(path, precision=precision)
    assert other.model.energy.weight.dtype == (
        torch.float64 if precision == "mesh32" else torch.float32
    )
    assert other.model.solvers["charge"].potential.smearing.dtype == (
        torch.float64 if precision == "neural32" else torch.float32
    )
    assert abs(ref.get_potential_energy(a) - other.get_potential_energy(a)) < 2e-5
    np.testing.assert_allclose(
        ref.get_forces(a), other.get_forces(a), atol=2.0e-5, rtol=0
    )
    np.testing.assert_allclose(
        ref.get_stress(a), other.get_stress(a), atol=2.0e-6, rtol=0
    )
    with pytest.raises(ValueError):
        load_calculator(path, precision="fp16")
