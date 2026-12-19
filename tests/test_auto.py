"""Architecture search tests with and without the optional torch installation."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from ase.io import read as atoms_read
from ase.io import write as export

from compact_mlff import api
from compact_mlff.auto import search, workflow
from compact_mlff.study.storage import inventory, read, write

make = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/portable.py")
)["make"]
policy = dict(
    epochs=[1, 2],
    seeds=[17, 41],
    repeats=3,
    candidates=3,
    attempts=3,
    md=dict(steps=10, dt_fs=0.1, temperature_K=10),
    objective="accurate",
)


def inputs(root):
    make(root, "solid")
    assert api.ingest(root / "recipe.json", root / "data")["ready"]
    return root / "data/study.yaml"


def test_frontier_has_only_eligible_rows():
    def row(k, r, t):
        return dict(
            name=k,
            ratio=r,
            p95_ms=t,
            bytes=42,
            peak_gpu_bytes=0,
            rejected=[] if r <= 1 else ["accuracy"],
        )

    rows = [
        row("slow", 0.1, 10),
        row("fast", 0.9, 1),
        row("dominated", 0.95, 3),
        row("failed", 2, 0.1),
    ]
    result = search.pareto(rows)
    assert result["front"] == ["slow", "fast"]
    assert result["recommendations"]["fastest"] == "fast"
    assert search.pareto(rows[-1:])["recommendations"] == {}
    for options in (
        dict(epochs=[5, 2]),
        dict(seeds=[1, 1]),
        dict(repeats=2),
        dict(candidates=1),
        dict(teacher_weight=1.1),
        dict(objective="wrong"),
    ):
        with pytest.raises(ValueError):
            workflow.settings(options)
    with pytest.raises(ValueError):
        search.catalog(4.0, {"../bad": {}})


def test_search_order_and_database(tmp_path):
    grid = search.catalog(4.0, {})
    data = dict(
        elements=["O", "H"],
        periodic=True,
        frames=10,
        atoms=192,
        effective_rank=1,
        energy_sd_meV_atom=2,
        force_percentiles_eV_A=[1, 2, 3, 4],
    )
    db = tmp_path / "trials.db"
    protocol = dict(signature=data, hardware="cpu")
    result = [dict(name="message-32", spec=grid["message-32"], ratio=0.3, p95_ms=1.0)]
    search.save_history(db, protocol, result)
    search.save_history(db, protocol, result)
    r = search.recommend(db, data, "cpu", grid, 4)
    assert "message-32" in r["selected"] and r["prior"]["message-32"]["samples"] == 1
    assert not search.recommend(db, data, "cuda", grid, 4)["prior"]
    assert not search.recommend(db, dict(data, elements=["Ar"]), "cpu", grid, 4)[
        "prior"
    ]


def test_grouping(tmp_path):
    cfg = inputs(tmp_path / "input")
    c, pool, valid, _ = workflow.science.prepare(cfg, policy["md"])
    train, tune = workflow.split(pool, 17)
    assert not {f.parent for f in train} & {f.parent for f in tune + valid}
    assert len(train) + len(tune) == len(pool)


def test_training_resume_and_distillation(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from compact_mlff.auto import training

    cfg = inputs(tmp_path / "input")
    out = tmp_path / "auto"
    db = tmp_path / "history.db"
    real = training.atomic_save

    def halt(path, record):
        real(path, record)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(training, "atomic_save", halt)
        with pytest.raises(RuntimeError, match="interrupted"):
            workflow.automate(cfg, out, policy, database=db)
    with pytest.raises(ValueError, match="Immutable"):
        workflow.automate(cfg, out, dict(policy, repeats=5), database=db, resume=True)
    result = workflow.automate(cfg, out, policy, database=db, resume=True)
    assert result["verified"] and result["status"] == "DEVELOPMENT_MATCH"
    assert result["accepted_teacher_labels"] > 0
    assert workflow.verify_auto(out) == result
    c = read(out / "protocol.json")
    labels = read(out / "distillation.json")["result"]["labels"]
    assert all(r["role"] == "teacher" and r["parent"] in c["train"] for r in labels)
    assert not any(a.calc for a in atoms_read(out / "proposals.extxyz", index=":"))
    assert read(out / "trials/student-17.json")["result"]["trace"][-1]["teacher"] == 0
    assert read(out / "trials/distilled-17.json")["result"]["trace"][-1]["teacher"] > 0
    with api.open_model(out / "model") as calc:
        a = atoms_read(cfg.parent / "valid.extxyz")
        a.calc = calc
        assert np.isfinite(a.get_stress()).all()
    # A regenerated checksum cannot make an inconsistent tuning record valid.
    from compact_mlff.physics.base import content_hash

    finalist = out / "finalists.json"
    backup = finalist.read_bytes()
    data = read(finalist)
    data["result"]["rows"][0]["metrics"]["rows"][0]["group"] = "different"
    data["digest"] = content_hash(data["result"])
    write(finalist, data, replace=True)
    write(out / "CONTENTS.json", inventory(out), replace=True)
    with pytest.raises(ValueError, match="source groups"):
        workflow.verify_auto(out)
    finalist.write_bytes(backup)
    modified = read(out / "auto.json")
    modified["selected"] = "bad"
    write(out / "auto.json", modified, replace=True)
    write(out / "CONTENTS.json", inventory(out), replace=True)
    with pytest.raises(ValueError, match="decision"):
        workflow.verify_auto(out)


def test_validation_blind_and_no_export(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    cfg = inputs(tmp_path / "data")
    p = dict(policy, max_bytes=1, distance_limit=1.0e-12)
    one = workflow.automate(cfg, tmp_path / "a", p)
    file = cfg.parent / "valid.extxyz"
    frames = atoms_read(file, index=":")
    for a in frames:
        a.calc.results["energy"] += 200
    export(file, frames)
    two = workflow.automate(cfg, tmp_path / "b", p)
    for result in (one, two):
        assert result["status"] == "NO_MATCH" and not result["winner"]
        assert not result["accepted_teacher_labels"]
    assert "validation" in two["failed"] and not (tmp_path / "b/model").exists()
    assert (
        read(tmp_path / "a/locked.json")["result"]
        == read(tmp_path / "b/locked.json")["result"]
    )


@pytest.mark.parametrize("family", ["radial", "angular", "message"])
def test_conservative_forces_and_stress(tmp_path, family):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from compact_mlff.auto import neural
    from compact_mlff.evaluation.stress import stress_consistency
    from compact_mlff.science.potential import Fits

    c, pool, valid, _ = workflow.science.prepare(inputs(tmp_path / "data"), {})
    prior = Fits(pool, 3.5).fit(pool, c["arms"]["wide"])
    model = neural.Residual(search.catalog(3.5, {})[family + "-8"], prior).double()
    calc = neural.NeuralCalculator(neural.payload(model))
    a = valid[0].atoms.copy()
    assert stress_consistency(a, calc)["status"] == "PASS"
    a.calc = calc
    f = a.get_forces()
    assert np.max(abs(f.sum(0))) < 1e-6
    a.positions[0, 0] += 1e-5
    e1 = a.get_potential_energy()
    a.positions[0, 0] -= 2e-5
    assert np.isclose(f[0, 0], (a.get_potential_energy() - e1) / 2e-5, atol=1e-5)


def test_confirmation_and_timing(tmp_path):
    pytest.importorskip("torch").set_num_threads(1)
    from ase.calculators.morse import MorsePotential

    cfg = inputs(tmp_path / "inputs")
    out = tmp_path / "run"
    checks = {"force_rmse": {"limit": 1.0}}
    opts = dict(
        policy,
        qualification=dict(min_md_fs=1, min_groups=1, require_checks=list(checks)),
        md=dict(policy["md"], checks=checks),
    )
    with pytest.raises(ValueError, match="Parameter limit"):
        api.automate(cfg, tmp_path / "blocked", dict(opts, max_parameters=1))
    assert api.automate(cfg, out, opts)["winner"]
    api.retime(cfg, out, tmp_path / "timing", blocks=2, repeats=3)
    a = atoms_read(cfg.parent / "valid.extxyz")
    a.set_cell(a.cell.array * 1.01, scale_atoms=True)
    a.info.update(role="confirmation", group_id="fresh", system="sample")
    a.calc = MorsePotential(**read(tmp_path / "inputs/recipe.json")["settings"])
    a.get_forces()
    ext = tmp_path / "new.extxyz"
    export(ext, a)
    api.confirm(cfg, out, ext, tmp_path / "check")
    result = api.qualify(out, tmp_path / "check", tmp_path / "deploy")
    assert result["status"] == "PASSED_DECLARED_CHECKS", result
    assert (tmp_path / "deploy/model").is_dir()
