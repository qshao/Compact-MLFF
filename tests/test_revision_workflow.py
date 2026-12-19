"""Replay, interruption and independent confirmation through the public API."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write as save

from compact_mlff import api
from compact_mlff.study.storage import read
from compact_mlff.uncertainty import replay
from compact_mlff.uncertainty.protocol import STRATEGIES


def frame(role, i, energy=-1.0):
    atoms = Atoms("Ar2", positions=[[0, 0, 0], [1.9 + 0.03 * i, 0, 0]])
    atoms.info.update(group_id=f"source-{i}", role=role, method="unit", system="ar")
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=np.zeros((2, 3)))
    return atoms


@pytest.fixture
def inputs(tmp_path):
    folder = tmp_path / "inputs"
    folder.mkdir()
    save(folder / "pool.extxyz", [frame("pool", i) for i in range(12)])
    save(folder / "valid.extxyz", [frame("valid", i) for i in range(13, 16)])
    cfg = dict(
        scope="development",
        seed=123,
        cutoff=4.0,
        radius=0.15,
        methods=dict(ref=dict(engine="stored", id="unit", cost=1)),
        target="ref",
        models=dict(base=dict(family="pair", width=8)),
        systems=dict(ar=dict(pool="pool.extxyz", valid="valid.extxyz", weight=1.0)),
        accuracy=dict(
            force_meV_A=10.0, energy_meV_atom=10.0, worst_meV_A=20.0, method_fraction=0.25
        ),
        budget=dict(calibration=4, rounds=2, batch=2, max_calls=13, stop_when_met=False),
    )
    path = folder / "study.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, tmp_path / "study"


def test_replay_and_confirmation(inputs, tmp_path):
    path, out = inputs
    result = api.revise(
        path, out, seeds=[5], calibration_groups=2, audit_slots=1, attempts=6, keep=2
    )
    assert result["status"] == "DEVELOPMENT_MATCH" and result["matched_costs"]
    assert set(result["summary"]) == set(STRATEGIES)
    roles = read(out / "5/roles.json")
    calibration = {f["id"] for f in roles["calibration"]}
    assert len(calibration) == 2
    for arm in STRATEGIES:
        locked = read(out / "5" / arm / "1/selection.json")
        assert locked["calls"] == 13 and locked["cost"] == 26
        assert not calibration.intersection(locked["train"] + locked["picked"])
        assert not calibration.intersection(locked["predictions"])
        assert all(
            "failed" not in p and "error_meV_A" not in p["atoms"][0]
            for p in locked["predictions"].values()
        )
        assert sum(r["selected"] and r["audit"] for r in locked["ranking"]) == 1
        if arm == "intervention":
            assert (
                locked["adaptation"]["action"]
                == read(out / "5/intervention/0/outcome.json")["diagnosis"]["action"]
            )
    assert read(out / "5/proposals.json")["label_calls"] == 0
    check = tmp_path / "external.extxyz"
    save(check, frame("confirmation", 18))
    assert api.confirm(path, out, check, tmp_path / "comparison")["status"] == "MET_LIMITS"
    save(check, frame("confirmation", 1))
    with pytest.raises(ValueError, match="confirmation"):
        api.confirm(path, out, check, tmp_path / "reused")
    (out / "5/random/0/outcome.json").write_text("{}")
    with pytest.raises(ValueError, match="evidence"):
        api.verify_revision(out)


def test_validation_labels_do_not_choose_acquisitions(inputs, tmp_path):
    path, out = inputs
    api.revise(path, out, seeds=[2])
    save(path.parent / "valid.extxyz", [frame("valid", i, energy=99.0) for i in range(13, 16)])
    other = tmp_path / "second"
    result = api.revise(path, other, seeds=[2])
    assert result["status"] == "NO_MATCH" and not (other / "model").exists()
    for arm in STRATEGIES:
        for iteration in ["0", "1"]:
            location = Path("2") / arm / iteration / "selection.json"
            assert (out / location).read_bytes() == (other / location).read_bytes()


def test_replay_resume(inputs, monkeypatch):
    path, out = inputs

    def stop(*args, **kwargs):
        raise RuntimeError("simulated interruption")

    with monkeypatch.context() as m:
        m.setattr(replay, "crossed", stop)
        with pytest.raises(RuntimeError, match="interruption"):
            api.revise(path, out, seeds=[9])
    selected = out / "9/intervention/1/selection.json"
    stamp = selected.stat().st_mtime_ns
    with pytest.raises(ValueError, match="Immutable"):
        api.revise(path, out, seeds=[8], resume=True)
    assert api.revise(path, out, seeds=[9], resume=True)["verified"]
    assert selected.stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="interrupted"):
        api.revise(path, out, seeds=[9], resume=True)


def test_protocol_gates(inputs):
    path, out = inputs
    for policy in (
        dict(seeds=[]),
        dict(seeds=[1, 1]),
        dict(audit_slots=2),
        dict(calibration_groups=10),
        dict(attempts=2, keep=3),
    ):
        with pytest.raises(ValueError):
            api.revise(path, out, **policy)
        assert not out.exists()
    cfg = yaml.safe_load(path.read_text())
    cfg["convergence"] = {"max_cost": 15}
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="funded"):
        api.revise(path, out)
