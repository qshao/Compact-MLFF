"""Tests for P18 controlled intervention comparisons, using development data only."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from compact_mlff.study.inputs import Frame
from compact_mlff.study.storage import write
from compact_mlff.uncertainty.revision import (
    crossed,
    diagnose,
    fit_variant,
    reference_audit,
)


def observation(**kwargs):
    fields = dict(
        id="f",
        group="source",
        system="s",
        ratio=2.0,
        failed=True,
        calibrated=True,
        spread=1.0,
        force_meV_A=100.0,
        risk=0.3,
        novelty=0.05,
    )
    return dict(fields, **kwargs)


@pytest.mark.parametrize(
    ("changes", "action"),
    [
        ({}, "test_challenger"),
        (dict(novelty=0.6), "collect_data"),
        (dict(failed=False, ratio=0.1, risk=0.9), "recalibrate"),
        (dict(failed=False, ratio=0.1), "audit"),
        (dict(transfer_failed=True), "review_reference"),
        (dict(spread=120), "inconclusive"),
    ],
)
def test_diagnosis(changes, action):
    data = diagnose([observation(**changes)], radius=0.1)
    assert data["action"] == action
    assert data["disable_correction"] == changes.get("transfer_failed", False)
    json.dumps(data, allow_nan=False)


def test_diagnose_audit():
    assert diagnose([], radius=0.2)["action"] == "inconclusive"
    label = dict(energy=0.0, forces=[[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]])
    audit = reference_audit(label, tolerance_meV_A=20.0)
    result = diagnose([observation(**audit)], radius=0.2)
    assert result["action"] == "review_reference"
    assert audit["net_force_meV_A"] == 100.0
    assert label["forces"][1][1] == 0.1
    with pytest.raises(ValueError, match="development"):
        diagnose([observation(role="confirmation")], radius=0.2)
    peers = [observation(id=g, group=g, failed=False, ratio=0.1) for g in ("a", "b")]
    assert diagnose([*peers, observation(ratio=4.0)], radius=0.2)["action"] == "review_reference"


@pytest.fixture
def experiment():
    cfg = dict(
        cutoff=4.0, accuracy=dict(energy_meV_atom=100.0, force_meV_A=100.0, worst_meV_A=500.0)
    )
    frames = []
    labels = {}
    for i in range(7):
        atoms = Atoms("Ar2", positions=[[0, 0, 0], [1.8 + i * 0.03, 0, 0]])
        ident = f"f{i}"
        frames.append(
            Frame(
                ident,
                "argon",
                "pool" if i < 5 else "valid",
                f"group{i}",
                atoms,
                np.empty((2, 1)),
                ident,
            )
        )
        labels[ident] = dict(energy=-1.0, forces=np.zeros((2, 3)).tolist())
    return frames[:3], frames[3:5], frames[5:], labels, cfg


def test_crossed(experiment, tmp_path):
    result = crossed(*experiment, seed=5)
    json.dumps(result, allow_nan=False)
    v = result["variants"]
    assert v["A"]["training_sha256"] == v["C"]["training_sha256"]
    assert v["B"]["training_sha256"] == v["D"]["training_sha256"]
    assert v["B"]["training_sha256"] != v["A"]["training_sha256"]
    assert result["winner"] in v
    assert not result["application_validated"]
    for key in "ABCD":
        row = v[key]
        assert not set(row["train_ids"]) & set(result["validation_ids"])
        assert row["deployable"] and row["latency_ms"] >= 0
        assert "argon" in row["systems"]
        train, extra, _, labels, cfg = experiment
        _, model = fit_variant(
            train + (extra if key in "BD" else []), labels, cfg, seed=5, challenger=key in "CD"
        )
        path = tmp_path / key
        write(path, model)
        assert row["bytes"] == path.stat().st_size
        assert row["model_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    limited = crossed(*experiment, seed=5, limits={"max_bytes": 1})
    assert limited["recommendation"] == "inconclusive"
    assert limited["winner"] is None


def test_separation_and_residuals(experiment):
    train, extra, valid, labels, cfg = experiment
    with pytest.raises(ValueError, match="Overlapping"):
        crossed(train, extra, [replace(valid[0], parent=train[0].parent)], labels, cfg, seed=7)
    with pytest.raises(ValueError, match="pool"):
        crossed(train, valid, extra, labels, cfg, seed=7)
    original = crossed(train, [], valid, labels, cfg, seed=7)
    labels[valid[0].id]["energy"] = 1000.0
    changed = crossed(train, [], valid, labels, cfg, seed=7)
    assert changed["winner"] is None
    for key in "ABCD":
        assert original["variants"][key]["model_sha256"] == changed["variants"][key]["model_sha256"]


def test_no_false_certainty_or_coverage(experiment):
    decision = diagnose([observation(spread=0, calibrated=False)], radius=0.1)
    assert decision["action"] == "inconclusive"
    train, added, valid, labels, cfg = experiment
    cfg.update(radius=0.1, convergence={"coverage": 0.9})
    for frame in train + added:
        frame.x[:] = 0.0
    for frame in valid:
        frame.x[:] = 1.0
    result = crossed(train, added, valid, labels, cfg, seed=7)
    assert result["winner"] is None
    assert all("coverage" in row["rejected"] for row in result["variants"].values())
