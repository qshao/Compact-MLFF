import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from compact_mlff.study.storage import read, write


def demo(tmp_path):
    from compact_mlff import api

    source = tmp_path / "source"
    runpy.run_path(str(Path(__file__).parents[1] / "examples/portable.py"))["make"](
        source, "solid"
    )
    api.ingest(source / "recipe.json", source / "data")
    file = tmp_path / "project.json"
    write(
        file,
        dict(
            study="source/data/study.yaml",
            output="result",
            coverage=dict(clusters=3, steps=2),
        ),
    )
    return file


def test_end_to_end(tmp_path):
    from compact_mlff.portfolio.workflow import run, verify

    p = demo(tmp_path)
    r = run(p)
    out = tmp_path / "result"
    assert r == verify(out) == run(p, resume=True)
    assert not r["application_validated"]
    assert (out / "index.html").exists()
    c = read(out / "coverage.json")
    assert c["clusters"] and set(c["retained"]) <= set(c["weights"])
    assert not set(c["protected"]) & set(c["weights"])
    assert c["after"] <= c["before"] * (1 + c["tolerance"]) + 1e-10
    (out / "coverage.json").write_text("{}")
    with pytest.raises(ValueError):
        verify(out)


def test_statistics():
    from compact_mlff.portfolio.statistics import estimate

    r = estimate(np.random.default_rng(2).normal(size=1024), 0.2)
    assert r["converged"] and r["effective_samples"] > 10
    assert not estimate(np.arange(256), 1)["converged"]
    assert not estimate([1] * 100, 0.01)["converged"]
    with pytest.raises(ValueError):
        estimate([np.nan], 1)


def test_bad_policy(tmp_path):
    from compact_mlff.portfolio.workflow import run

    p = demo(tmp_path)
    p.write_text(json.dumps(dict(read(p), unsupported=True)))
    with pytest.raises(ValueError):
        run(p)


def test_adaptive_retry(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from compact_mlff.auto import training

    def attempt(*args):
        if not args[-1]:
            raise FloatingPointError("bad epoch")
        return args[-1]

    monkeypatch.setattr(training, "_attempt", attempt)
    assert (
        training.train(
            tmp_path / "c.pt", {}, {}, [], [], 3, 1, "cpu", {"retries": 1}, "id"
        )
        == 1
    )
    assert read(tmp_path / "c.3.0.failure.json")["seed"] == 1


def test_calibration_contact():
    from ase import Atoms

    from compact_mlff.runtime.calibration import contact_scale

    a = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [6, 0, 0]])
    x = contact_scale(a, 2)
    assert x[0] == x[1] > x[2] == 1


def test_graph_guard(tmp_path, monkeypatch):
    from ase import Atoms

    from compact_mlff.runtime import lammps

    def segment(*args, **kwargs):
        return dict(median=200 if kwargs["graph"] else 100, steps_per_second=[1, 2, 3])

    def end(path, a):
        b = a.copy()
        if path.name == "capture-1":
            b.positions += 0.1
        return b

    a = Atoms("H", positions=[[0, 0, 0]], cell=[5] * 3, pbc=True)
    monkeypatch.setattr(lammps, "segment", segment)
    monkeypatch.setattr(lammps, "endpoint", end)
    assert not lammps.tune_graph(tmp_path, None, None, None, a, {})


def test_extensions(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ase import Atoms
    from ase.calculators.morse import MorsePotential

    from compact_mlff.portfolio import extensions, workflow

    def entries(group, name):
        def provider(training, options):
            assert {f.role for f in training} == {"pool"}
            return MorsePotential()

        def observable(atoms, options):
            return atoms.positions[0, 0]

        return [
            SimpleNamespace(
                dist=SimpleNamespace(name="demo", version="1"),
                value="demo",
                load=lambda: provider if group.endswith("backend") else observable,
            )
        ]

    monkeypatch.setattr(extensions.metadata, "entry_points", entries)
    p = demo(tmp_path)
    write(p, dict(read(p), backends={"morse": {}}), replace=True)
    workflow.run(p)
    assert "morse" in read(tmp_path / "result/alternatives.json")
    result = extensions.series(
        [Atoms("H", positions=[[i, 0, 0]]) for i in range(10)],
        {"x": {"half_width": 0.1}},
    )
    assert result["x"]["mean"] == 4.5


def test_fixed_water_check():
    from ase.build import molecule
    from compact_mlff.runtime.campaign import water_check
    from compact_mlff.physics.water import infer_molecules

    a = molecule("H2O")
    a.set_cell([9, 9, 9])
    a.pbc = True
    topology = infer_molecules(a)
    assert water_check(a, topology) is None
    a.positions[1, 0] += 2
    assert water_check(a, topology)
