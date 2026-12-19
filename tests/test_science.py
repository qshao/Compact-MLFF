from pathlib import Path
import runpy
import numpy as np
import pytest
from ase import Atoms
from ase.io import read as atoms_read, write as export
from ase.calculators.singlepoint import SinglePointCalculator
from compact_mlff import api
from compact_mlff.study.storage import read, write, inventory
from compact_mlff.science import workflow, grouped
from compact_mlff.science.potential import Potential, Fits, coulomb
from compact_mlff.evaluation.stress import stress_consistency

make = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/portable.py")
)["make"]
opts = dict(steps=10, stride=2, attempts=2, seeds=[13, 21])


def fixture(root, kind="solid"):
    make(root, kind)
    assert api.ingest(root / "recipe.json", root / "data")["ready"]
    return root / "data/study.yaml"


def test_solid_and_recovery(tmp_path, monkeypatch):
    path = fixture(tmp_path / "input")
    out = tmp_path / "out"
    with monkeypatch.context() as m:

        def stop(*args):
            raise RuntimeError("interrupted")

        m.setattr(workflow.probes, "physics", stop)
        with pytest.raises(RuntimeError, match="interrupted"):
            api.campaign(path, out, **opts)
    original = (out / "nested.json").read_bytes()
    with pytest.raises(ValueError, match="Immutable"):
        api.campaign(path, out, resume=True, margin=3.0, **opts)
    result = api.campaign(path, out, resume=True, **opts)
    assert api.verify_campaign(out) == result and result["verified"]
    assert original == (out / "nested.json").read_bytes()
    assert result["live_calls"] == 0 and not result["application_validated"]
    cv = read(out / "nested.json")["result"]
    assert all(o["group"] not in o["train"] for o in cv["outer"])
    assert len(cv["outer"]) == 4 and "stress" in cv["scores"]
    assert read(out / "physics.json")["result"]["stress"]["status"] == "PASS"
    assert (
        read(out / "learning.json")["result"]["forecast"]["status"]
        == "insufficient_group_counts"
    )
    assert result["paired"]["decision"] == "inconclusive"
    for a in atoms_read(out / "proposals.extxyz", index=":"):
        assert a.calc is None and a.info["role"] == "proposal"
    write(out / "science.json", dict(result, status="APPROVED"), replace=True)
    write(out / "CONTENTS.json", inventory(out), replace=True)
    with pytest.raises(ValueError, match="decision"):
        api.verify_campaign(out)


def test_validation_cannot_select(tmp_path):
    path = fixture(tmp_path / "input", "ion")
    first = api.campaign(path, tmp_path / "first", **opts)
    assert first["verified"]
    valid = path.parent / "valid.extxyz"
    frames = atoms_read(valid, index=":")
    for a in frames:
        a.calc.results["energy"] += 100
    export(valid, frames)
    second = api.campaign(path, tmp_path / "second", **opts)
    assert "validation" in second["failed"]
    for item in ("nested", "learning", "quality", "frozen", "diagnosis", "exploration"):
        assert (
            read(tmp_path / "first" / (item + ".json"))["result"]
            == read(tmp_path / "second" / (item + ".json"))["result"]
        )


def test_dipole_coupled_energy(tmp_path):
    path = fixture(tmp_path / "input", "ion")
    for role in ("pool", "valid"):
        atoms = []
        for i in range(4):
            r = 0.9 + i * 0.04 + (0.01 if role == "valid" else 0)
            a = Atoms("OH2", positions=[[0, 0, 0], [r, 0, 0], [0, 1, 0]])
            a.info.update(
                role=role, method="synthetic-morse-v1", group_id=f"{role}-{i}"
            )
            e, f, mu = coulomb(a, [1, 8], [0.4, -0.8])
            a.calc = SinglePointCalculator(a, energy=e, forces=f, dipole=mu)
            atoms.append(a)
        export(path.parent / (role + ".extxyz"), atoms)
    cfg = read(path)
    cfg.pop("chemistry")
    cfg["budget"]["max_calls"] = 8
    write(path, cfg, replace=True)
    c, pool, valid, _ = workflow.prepare(path, opts)
    arm = c["arms"]["dipole"]
    fits = Fits(pool, 3.5)
    fitted = fits.fit(pool, arm)
    assert np.allclose(fitted["charges"], [0.4, -0.8])
    assert max(r["dipole_eA"] for r in fits.errors(valid, fitted, arm)) < 1e-7
    with pytest.raises(ValueError, match="Pool-only"):
        fits.fit(valid, arm)
    assert workflow.probes.physics(fitted, valid, 3)["passed"]
    assert api.campaign(path, tmp_path / "out", **opts)["verified"]


def test_stress_matters(tmp_path):
    path = fixture(tmp_path / "input")
    c, pool, valid, _ = workflow.prepare(path, opts)
    fits = Fits(pool, c["policy"]["cutoff"])
    first = fits.fit(pool, c["arms"]["stress"])
    for f in pool:
        f.atoms.calc.results["stress"] += 0.05
    other = Fits(pool, c["policy"]["cutoff"]).fit(pool, c["arms"]["stress"])
    assert first["weights"] != other["weights"]
    assert stress_consistency(valid[0].atoms, Potential(first))["status"] == "PASS"


def test_counts_and_budget(tmp_path):
    path = fixture(tmp_path / "input")
    cfg = read(path)
    cfg["budget"]["max_calls"] = 6
    write(path, cfg, replace=True)
    with pytest.raises(ValueError, match="Budget"):
        workflow.prepare(path, opts)
    with pytest.raises(ValueError):
        workflow.prepare(path, dict(steps=0))
    assert grouped.paired([-20.0] * 8, 17, 5)["decision"] == "lower_error_signal"
    assert grouped.paired([30.0, -30.0] * 4, 17, 5)["decision"] == "inconclusive"
    points = [dict(mean_frames=i, mean_error=10 + 100 / i**0.5) for i in range(1, 8)]
    assert grouped.extrapolate(points)["floor"] == pytest.approx(10, abs=1e-4)
    assert grouped.extrapolate(points[::-1])["status"] == "unstable_curve"


def test_bundle_and_confirmation(tmp_path):
    from ase.calculators.morse import MorsePotential

    path = fixture(tmp_path / "inputs")
    out = tmp_path / "out"
    summary = api.campaign(path, out, **opts)
    assert summary["winner"]
    a = atoms_read(path.parent / "valid.extxyz")
    with api.open_model(out / "model") as calc:
        a.calc = calc
        assert np.isfinite(a.get_stress()).all()
    a.set_cell(a.cell.array * 1.01, scale_atoms=True)
    a.info.update(role="confirmation", group_id="fresh", system="sample")
    a.calc = MorsePotential(**read(tmp_path / "inputs/recipe.json")["settings"])
    a.get_forces()
    ext = tmp_path / "independent.extxyz"
    export(ext, a)
    assert (
        api.confirm(path, out, ext, tmp_path / "confirmed")["model"]
        == summary["winner"]["sha256"]
    )
    a.info["group_id"] = "solid-pool-0"
    export(ext, a)
    with pytest.raises(ValueError, match="source group"):
        api.confirm(path, out, ext, tmp_path / "blocked")
    reg = tmp_path / "registry"
    assert api.promote(
        reg, out, path.parent, dict(radius=2.0, checks={"force_rmse": dict(limit=1.0)})
    )["accepted"]


def test_application_rejection(tmp_path):
    path = fixture(tmp_path / "input")
    out = tmp_path / "out"
    result = api.campaign(path, out, checks=dict(force_rmse=dict(limit=0.0)), **opts)
    assert (
        "application" in result["failed"]
        and not result["winner"]
        and not (out / "model").exists()
    )
