"""Development diagnostics, derivatives, sampling and dynamics guards."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.calculators.morse import MorsePotential

from compact_mlff.runtime.campaign import config, stable
from compact_mlff.science.develop import audit, run
from compact_mlff.science.sampling import Umbrella, water, wham
from compact_mlff.study.storage import read, write


def central(a):
    h = 1e-5
    a.positions[1, 0] += h
    e = a.get_potential_energy()
    a.positions[1, 0] -= 2 * h
    value = (a.get_potential_energy() - e) / (2 * h)
    a.positions[1, 0] += h
    return value


@pytest.mark.parametrize("periodic", [False, True])
def test_polar(periodic):
    pytest.importorskip("torch")
    from compact_mlff.science.polar import Polar, settings

    a = molecule("H2O")
    a.rotate(42, "z")
    a.set_cell([[8, 0, 0], [1, 7, 0], [0.7, 0, 9]])
    a.pbc = periodic
    a.info["total_charge_e"] = 0 if periodic else 1
    spec = settings(a)
    spec["weights"] = np.linspace(-0.2, 0.3, 8).tolist()
    a.calc = Polar(spec)
    assert a.get_charges().sum() == pytest.approx(spec["charge"], abs=1e-12)
    force = a.get_forces()
    assert force[1, 0] == pytest.approx(central(a), abs=1e-7)
    assert np.linalg.norm(force.sum(0)) < 1e-10
    if periodic:
        stress = a.get_stress()[0]
        cell = a.cell.copy()
        volume = a.get_volume()
        h = 1e-5
        a.set_cell(cell @ np.diag([1 + h, 1, 1]), scale_atoms=True)
        e = a.get_potential_energy()
        a.set_cell(cell @ np.diag([1 - h, 1, 1]), scale_atoms=True)
        assert (e - a.get_potential_energy()) / (2 * h * volume) == pytest.approx(
            stress, abs=1e-8
        )
    else:
        mu = a.get_dipole_moment()
        a.translate([0.5, 0, 0])
        assert np.allclose(a.get_dipole_moment(), mu + [0.5, 0, 0])
        a.rotate(90, "z")
        assert np.allclose(a.get_forces(), force[:, [1, 0, 2]] * [-1, 1, 1])
    a.info["total_charge_e"] += 1
    with pytest.raises(ValueError):
        a.get_potential_energy()


def test_sampling():
    a = Atoms("H2", positions=[[0, 0, 0], [1.1, 0, 0]])
    a.calc = Umbrella(MorsePotential(), 0, 1, 1.0, 2.0)
    assert central(a) == pytest.approx(a.get_forces()[1, 0], abs=1e-6)
    with pytest.raises(ValueError, match="overlap"):
        wham([[1], [4]], [1, 4], 1.0, 300.0)
    x = np.linspace(1, 2, 100)
    p = wham([x, x], [1.25, 1.75], 0.1, 300.0, 10)
    assert np.allclose(p["pmf_eV"], p["pmf_eV"][::-1])
    a = molecule("H2O")
    a.set_cell([4, 8, 8])
    a.pbc = True
    a = a.repeat((2, 1, 1))
    series = []
    for _ in range(4):
        a.translate([0.5, 0, 0])
        a.wrap()
        series.append(a.copy())
    row = water(series, 1.0, dict(coordination=[0, 1]))
    assert row["checks"]["coordination"] and abs(row["apparent_D_A2_ps"]) < 1e-10


def test_ensemble(tmp_path):
    p = tmp_path / "file.json"
    base = dict(
        study="study",
        lmp="lmp",
        plugin="p",
        start="a",
        auto="a",
        radius=1,
        spread_meV_A=5,
        ensemble="NPT",
    )
    write(p, base)
    with pytest.raises(ValueError):
        config(p)
    write(p, dict(base, resident=True), replace=True)
    policy = config(p)
    assert not stable(dict(temperature_K=300, volume_A3=20), 10, policy)
    assert not stable(dict(temperature_K=3000, volume_A3=10), 10, policy)


def test_development(tmp_path):
    from compact_mlff import api

    make = runpy.run_path(str(Path(__file__).parents[1] / "examples/portable.py"))[
        "make"
    ]
    source = tmp_path / "source"
    make(source, "solid")
    api.ingest(source / "recipe.json", source / "data")
    out = tmp_path / "evidence"
    spec = source / "data/study.yaml"
    report = run(spec, out)
    assert report == audit(out)
    lock = read(out / "selection.json")
    assert set(lock["retained"]) <= set(lock["train"])
    with pytest.raises(ValueError, match="overlapping"):
        run(spec, tmp_path / "new", prior=out)
    (out / "potential.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed"):
        audit(out)


def test_precision_rejection(tmp_path, monkeypatch):
    from compact_mlff.runtime import lammps

    def simulation(*args, **kwargs):
        if kwargs["mixed"]:
            raise lammps.ParityError("precision")
        return {"median": 1.0}

    monkeypatch.setattr(lammps, "segment", simulation)
    assert not lammps.select_precision(
        tmp_path, None, None, None, None, dict(temperature=300)
    )
    assert read(tmp_path / "precision.json")["selected"] == "double"


def test_polar_supervision():
    pytest.importorskip("torch")
    from compact_mlff.science.polar import fit, settings, Polar
    from compact_mlff.study.inputs import Frame
    from ase.calculators.singlepoint import SinglePointCalculator

    for periodic in (True, False):
        frames = []
        for i in range(2):
            a = molecule("H2O")
            a.positions[1, 0] += 0.1 * i
            a.set_cell([9, 9, 9])
            a.pbc = periodic
            a.calc = Polar(settings(a))
            a.get_forces()
            a.calc = SinglePointCalculator(a, **a.calc.results)
            frames.append(Frame(str(i), "demo", "pool", str(i), a, None, ""))
        assert np.isfinite(fit(frames, 4.0, 2)["loss"])
        frames[0].role = "valid"
        with pytest.raises(ValueError):
            fit(frames, 4.0, 1)


def test_proposal_lineage_and_cost():
    from compact_mlff.science.develop import queue
    from compact_mlff.study.inputs import Frame

    a = Atoms("H2")
    data = [
        Frame(str(i), "demo", "pool", str(i), a, np.array([[i]]), "") for i in range(4)
    ]
    cfg = dict(target="qe", methods=dict(qe=dict(cost=1)))
    plan = queue(data, data[:1], cfg, 3, {"3"})
    assert [p["id"] for p in plan["proposals"]] == ["2"]
    assert plan["planned_cost"] == 2 and plan["live_calls"] == 0
