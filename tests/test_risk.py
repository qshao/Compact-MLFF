import json
from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from compact_mlff.physics.cache import structure_hash
from compact_mlff.study import design
from compact_mlff.study.inputs import Frame
from compact_mlff.uncertainty.risk import RiskModel, reliability


@pytest.fixture
def dataset():
    cfg = dict(
        cutoff=4.0, radius=0.15, accuracy=dict(energy_meV_atom=10, force_meV_A=100, worst_meV_A=250)
    )
    frames = []
    labels = {}
    for i, r in enumerate(np.linspace(1.9, 3.5, 28)):
        a = Atoms("Ar2", positions=[[0, 0, 0], [r, 0, 0]])
        frame = Frame(
            str(i),
            "argon",
            "pool",
            f"group-{i}",
            a,
            design.descriptor(a, [18], 4),
            structure_hash(a),
        )
        frames.append(frame)
        labels[str(i)] = dict(
            energy=(r - 2) ** 2, forces=[[2 * (r - 2), 0, 0], [-2 * (r - 2), 0, 0]]
        )
    return frames, labels, cfg


def test_out_of_fold_prediction(dataset):
    frames, labels, cfg = dataset
    risk = RiskModel(frames[:5], labels, cfg)
    assert risk.summary["oof_frames"] == 5 and risk.summary["committee_size"] == 5
    f = replace(frames[-1], role="valid")
    row = risk.predict(f)
    assert row["calibrated"] and row["spread"] > 0 and row["novelty"] > 0
    assert 0 < row["risk"] < 1 and all(0 <= a["risk"] <= 1 for a in row["atoms"])
    model = design.fit(frames[:5], labels, [18], 4, 8)
    calc = design.PairCalculator(model)
    assert row["energy"] == pytest.approx(calc.get_potential_energy(f.atoms))
    assert np.allclose(row["forces"], calc.get_forces(f.atoms))
    original = json.dumps(row)
    result = risk.observe(f, labels[f.id], row)
    assert json.dumps(row) == original
    assert result["failed"] == (result["ratio"] > 1)
    json.dumps([result, reliability([result]), risk.summary], allow_nan=False)
    with pytest.raises(ValueError, match="Prediction"):
        risk.observe(frames[4], labels[f.id], row)


def test_abstain_without_support(dataset):
    frames, labels, cfg = dataset
    risk = RiskModel([replace(f, parent="one") for f in frames[:6]], labels, cfg)
    assert not risk.summary["calibrated"]
    assert risk.summary["committee_size"] == 0
    assert not risk.predict(frames[-1])["calibrated"]
    assert reliability([])["coverage"] is None
    with pytest.raises(ValueError, match="pool"):
        RiskModel([replace(frames[0], role="valid")], labels, cfg)
    with pytest.raises(ValueError, match="separate"):
        RiskModel(
            frames[:5],
            labels,
            cfg,
            calibration=[replace(frames[6], parent=frames[0].parent)],
            calibration_labels=labels,
        )
    with pytest.raises(ValueError, match="Overlapping"):
        RiskModel(
            frames[:5],
            labels,
            cfg,
            calibration=[replace(frames[0], id="dup", parent="dup")],
            calibration_labels=labels,
        )


def test_conformal_counts_groups_and_does_not_train_on_them(dataset):
    frames, labels, cfg = dataset
    f = frames[-1]
    cal = frames[5:24]
    few = [*cal[:-1], replace(cal[-1], parent=cal[0].parent)]
    small = RiskModel(frames[:5], labels, cfg, calibration=few, calibration_labels=labels)
    assert small.summary["calibration_groups"] == 18
    assert small.summary["conformal_factor"] is None
    risk = RiskModel(frames[:5], labels, cfg, calibration=cal, calibration_labels=labels)
    assert risk.summary["conformal_factor"] is not None
    row = risk.predict(f)
    changed = dict(labels)
    changed[cal[-1].id] = dict(energy=1.0, forces=np.ones((2, 3)) * 1e5)
    alt = RiskModel(frames[:5], labels, cfg, calibration=cal, calibration_labels=changed)
    after = alt.predict(f)
    assert after["risk"] == row["risk"] == small.predict(f)["risk"]
    assert after["forces"] == row["forces"]
    assert after["atoms"][0]["upper_meV_A"] > row["atoms"][0]["upper_meV_A"]
    observations = [risk.observe(x, labels[x.id], risk.predict(x)) for x in [f, *cal]]
    stats = reliability(observations)
    assert stats["interval_groups"] == 1 and stats["coverage"] in (0, 1)
