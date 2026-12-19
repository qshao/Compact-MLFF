import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as atoms_read
from ase.io import write as atoms_write

from compact_mlff.study.deploy import open_model
from compact_mlff.study.design import basis, descriptor
from compact_mlff.study.inputs import initialize, load_inputs
from compact_mlff.study.methods import Ledger
from compact_mlff.study.models import smallest
from compact_mlff.study.report import audit
from compact_mlff.study.run import run
from compact_mlff.study.storage import read


@pytest.fixture
def example(tmp_path):
    initialize(tmp_path / "input", "demo")
    config = tmp_path / "input" / "study.yaml"
    return config, tmp_path / "study", yaml.safe_load(config.read_text())


def save(path, cfg):
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def test_end_to_end(example):
    path, out, cfg = example
    cfg["systems"]["argon2"]["weight"] = 1000
    save(path, cfg)
    result = run(path, out)
    assert result["method"] == "approximate" and result["status"] == "SYNTHETIC_MATCH"
    check = audit(out)
    assert check["calls"] == 16 and check["winner"]["name"] == "pair6"
    history = read(out / "report.json")["history"]
    assert [h["training"] for h in history] == [4, 6, 8]
    assert history[0]["sampling"]["system"] == "argon2"
    assert history[0]["sampling"]["generated"] == 4
    assert all(p["system"] == "argon2" for p in history[0]["acquired"])
    acquired = [p["id"] for h in history for p in h["acquired"]]
    assert len(set(acquired)) == 4
    assert not list((out / "labels/approximate").glob("*-valid-*"))
    a = atoms_read(path.parent / "argon1-valid.extxyz")
    with open_model(out / "model") as calc:
        a.calc = calc
        assert np.isfinite(a.get_forces()).all()
        a.set_pbc(True)
        a.set_cell([15] * 3)
        with pytest.raises(ValueError, match="domain"):
            a.get_forces()
    with pytest.raises(RuntimeError, match="closed"):
        a.get_forces()
    (out / "model/potential.json").write_text("{}")
    with pytest.raises(ValueError):
        audit(out)
    with pytest.raises(ValueError), open_model(out / "model"):
        pass


def test_strict_no_match_and_budget(example):
    path, out, cfg = example
    cfg["accuracy"]["force_meV_A"] = 1e-9
    cfg["budget"]["max_calls"] = 13
    save(path, cfg)
    result = run(path, out)
    assert result["method"] == "reference" and result["status"] == "NO_MATCH"
    assert not (out / "model").exists()
    assert audit(out)["calls"] == 13
    assert read(out / "report.json")["stop"] == "CALL_LIMIT"


def test_recovery(example, monkeypatch):
    path, out, cfg = example
    original = Ledger.get

    def interrupt(self, frame, name):
        if len(self.used) == 13:
            raise RuntimeError("interrupted")
        return original(self, frame, name)

    with monkeypatch.context() as m:
        m.setattr(Ledger, "get", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            run(path, out)
    markers = {p: p.stat().st_mtime_ns for p in out.rglob("verified.json")}
    assert len(markers) == 13
    policy = path.read_text()
    path.write_text(policy + "\n")
    with pytest.raises(ValueError, match="Immutable"):
        run(path, out, resume=True)
    path.write_text(policy)
    run(path, out, resume=True)
    assert audit(out)["calls"] == 16
    assert all(p.stat().st_mtime_ns == t for p, t in markers.items())


@pytest.mark.parametrize(
    "mode", ["parent", "role", "duplicate", "charge", "holdout", "budget", "keys"]
)
def test_rejections(example, mode):
    path, out, cfg = example
    valid = path.parent / "argon1-valid.extxyz"
    frames = atoms_read(valid, index=":")
    if mode == "parent":
        frames[0].info["group_id"] = "argon1-pool"
    elif mode == "role":
        frames[0].info["role"] = "test"
    elif mode == "duplicate":
        frames[0].positions[:] = atoms_read(path.parent / "argon1-pool.extxyz").positions[::-1] + 1
    elif mode == "charge":
        frames[0].info["charge"] = 1
    elif mode == "holdout":
        cfg["systems"]["argon1"]["valid"] = "holdout.extxyz"
    elif mode == "budget":
        cfg["budget"]["max_calls"] = 11
    atoms_write(valid, frames)
    save(path, cfg)
    if mode == "keys":
        path.write_text(path.read_text() + "seed: 4\n")
    with pytest.raises(ValueError):
        load_inputs(path)


def test_stored(example):
    path, out, cfg = example
    cfg.pop("sampling")
    cfg.update(
        scope="development", methods=dict(reference=dict(engine="stored", cost=1, id="mock"))
    )
    cfg["budget"]["stop_when_met"] = True
    save(path, cfg)
    for file in path.parent.glob("*.extxyz"):
        frames = atoms_read(file, index=":")
        for a in frames:
            a.info["method"] = "mock"
            a.calc = SinglePointCalculator(a, energy=-3.0 * len(a), forces=np.zeros((len(a), 3)))
        atoms_write(file, frames)
    assert run(path, out)["status"] == "DEVELOPMENT_MATCH"
    assert audit(out)["calls"] == 8
    assert read(out / "report.json")["stop"] == "TARGETS_MET"


@pytest.mark.parametrize("periodic", [True, False])
def test_conservative_basis(periodic):
    a = Atoms(
        "OHH", positions=[[0, 0, 0], [0.96, 0, 0], [-0.23, 0.92, 0]], cell=[8] * 3, pbc=periodic
    )

    def value():
        return basis(a, [1, 8], 5.0, 6)

    e, f = value()
    np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-12)
    for i in range(len(a)):
        for k in range(3):
            a.positions[i, k] += 0.00001
            plus = value()[0]
            a.positions[i, k] -= 0.00002
            minus = value()[0]
            a.positions[i, k] += 0.00001
            np.testing.assert_allclose(f[i, k], (minus - plus) / 0.00002, atol=1e-8)
    before = descriptor(a, [1, 8], 5.0)
    a.rotate(90, "z")
    np.testing.assert_allclose(before, descriptor(a, [1, 8], 5.0), atol=1e-12)


def test_choose_only_passing():
    rows = [
        dict(bytes=n, passed=p, worst_ratio=r, name=str(n), iteration=0)
        for n, p, r in [(2, False, 0.5), (3, True, 0.99), (6, True, 0.1)]
    ]
    assert smallest(rows) == rows[1]
    assert smallest(rows[:1]) is None


def test_refuse_md_without_live_reference(example):
    path, _, cfg = example
    cfg.update(
        scope="development", methods={"reference": {"engine": "stored", "cost": 1, "id": "mock"}}
    )
    save(path, cfg)
    with pytest.raises(ValueError, match="live label"):
        load_inputs(path)


def test_energy_offset_uses_one_anchor_and_no_validation(example):
    from compact_mlff.study.methods import compare

    path, _, _ = example
    cfg, frames, _ = load_inputs(path)
    anchors = [f for f in frames if f.role == "pool"]
    perturb = {}

    class FakeLedger:
        def get(self, frame, name):
            assert frame.role == "pool"
            energy = -11.0 * len(frame.atoms)
            if name == "approximate":
                energy += (4.5 + perturb.get(frame.id, 0)) * len(frame.atoms)
            return {"energy": energy, "forces": np.zeros((len(frame.atoms), 3)), "seconds": 0}

    match = compare(cfg, anchors, FakeLedger())
    assert match["selected"] == "approximate"
    assert match["methods"]["approximate"]["offset_eV_atom"] == -4.5
    perturb[anchors[-1].id] = 0.002
    mismatch = compare(cfg, anchors, FakeLedger())
    assert mismatch["selected"] == "reference"
    assert mismatch["methods"]["approximate"]["failed"] == ["energy_meV_atom"]


def test_md_guard(example):
    path, out, cfg = example
    cfg["sampling"]["max_displacement_A"] = 1e-10
    save(path, cfg)
    with pytest.raises(ValueError, match="displacement"):
        run(path, out)
    assert not (out / "model").exists()
    assert not (out / "CONTENTS.json").exists()


def test_changed_receipt_blocks_recovery(example, monkeypatch):
    path, out, _ = example
    original = Ledger.get

    def interrupt(self, frame, name):
        if len(self.used) == 2:
            raise RuntimeError("stop")
        return original(self, frame, name)

    with monkeypatch.context() as m:
        m.setattr(Ledger, "get", interrupt)
        with pytest.raises(RuntimeError, match="stop"):
            run(path, out)
    marker = next(out.rglob("verified.json"))
    import json

    data = read(marker)
    data["point"]["energy"] += 1
    marker.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Changed label"):
        run(path, out, resume=True)


def test_native_development_firewall():
    from compact_mlff.backends.base import development_only

    manifest = {
        "schema": "study_development_v1",
        "splits": {"train": ["a"], "valid": ["b"]},
        "files": {"mace": {"train": {}, "valid": {}}},
        "groups": {"a": "run1", "b": "run2"},
        "energy_gauge": {"fitted_ids": ["a"]},
        "final_holdout_available": False,
    }
    assert development_only(manifest)
    manifest["groups"]["b"] = "run1"
    with pytest.raises(ValueError, match="overlap"):
        development_only(manifest)
    manifest["groups"]["b"] = "run2"
    manifest["energy_gauge"]["fitted_ids"].append("b")
    with pytest.raises(ValueError, match="manifest"):
        development_only(manifest)
