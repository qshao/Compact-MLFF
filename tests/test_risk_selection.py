"""Regression checks for P18 label-free selection and targeted generation."""

import json
from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from compact_mlff.physics.cache import structure_hash
from compact_mlff.study.chemistry import geometry_key
from compact_mlff.study.design import descriptor
from compact_mlff.study.inputs import Frame
from compact_mlff.uncertainty.selection import STRATEGIES, generate, select


def frame(name, a=None, parent=None):
    if a is None:
        a = Atoms("Ar2", positions=[[0, 0, 0], [1.9, 0, 0]])
    return Frame(
        name,
        "one",
        "pool",
        parent or name,
        a,
        descriptor(a, sorted(set(a.numbers)), 3.5),
        structure_hash(a),
    )


class Hotspot:
    @staticmethod
    def predict(f):
        return dict(
            risk=0.7,
            spread=24.0,
            novelty=0.8,
            calibrated=False,
            atoms=[dict(risk=float(i == 1)) for i in range(len(f.atoms))],
        )


@pytest.mark.parametrize("kind", ["water", "cu", "other"])
def test_hotspot_proposals(kind):
    if kind == "cu":
        a = bulk("Cu", cubic=True).repeat((2, 2, 2))
        ops = {"strain", "displace"}
    elif kind == "water":
        a = Atoms(
            "OH2OH2",
            positions=[
                [0, 0, 0],
                [0.96, 0, 0],
                [-0.24, 0.93, 0],
                [3, 0, 0],
                [3.96, 0, 0],
                [2.76, 0.93, 0],
            ],
        )
        ops = {"water_rotate", "water_separation"}
    else:
        a = Atoms("Ar2", positions=[[0, 0, 0], [2.9, 0, 0]])
        ops = {"displace"}
    a.calc = SinglePointCalculator(a, energy=3.5, forces=np.ones((len(a), 3)))
    a.info["method"] = "private"
    parent = frame("p", a)

    def run():
        return generate([parent], [], {"cutoff": 3.5}, Hotspot(), seed=32, attempts=8, keep=8)

    frames, evidence = run()
    assert evidence == run()[1]
    json.dumps(evidence, allow_nan=False)
    assert evidence["label_calls"] == 0
    assert evidence["admissible"] + sum(evidence["rejected"].values()) == 8
    assert {row["operation"] for row in evidence["selected"]} == ops
    assert all(row["hotspot"] == 1 for row in evidence["selected"])
    assert all(f.atoms.calc is None and "method" not in f.atoms.info for f in frames)
    for i, f in enumerate(frames):
        assert not any(
            np.max(abs(geometry_key(f.atoms) - geometry_key(g.atoms))) <= 1e-5
            for g in [parent, *frames[:i]]
        )
    assert a.info["method"] == "private" and a.calc is not None


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_replay_affordability(strategy):
    tr = frame("train")
    val = replace(frame("probe"), role="valid")
    pool = [frame(str(i)) for i in range(4)]
    pred = {f.id: Hotspot.predict(f) for f in pool}
    prices = {f.id: 10.0 if i == 3 else 1.0 for i, f in enumerate(pool)}
    picks, rows = select(
        [tr],
        pool,
        pred,
        prices,
        strategy=strategy,
        batch=4,
        budget=2.0,
        seed=2,
        audit_slots=1,
        adaptive_context=dict(
            validation=[val], errors={"one": 2.0}, weights={"one": 1.0}, radius=0.3
        ),
    )
    json.dumps(rows, allow_nan=False)
    assert len(picks) == 2 and len({f.id for f in picks}) == 2 and pool[-1] not in picks
    assert [row["audit"] for row in rows if row["selected"]] == [True, False]
    gains = [row["logdet_gain"] for row in rows if row["selected"]]
    assert gains[1] < gains[0]


def test_balancing_and_gates():
    tr = frame("train")
    pool = [frame("a", parent="common"), frame("b", parent="common"), frame("c")]

    def run(pool):
        return select(
            [tr],
            pool,
            {f.id: Hotspot.predict(f) for f in pool},
            dict(a=1, b=1, c=2),
            strategy="intervention",
            batch=3,
            budget=3.0,
            seed=2,
            scorer=lambda name, m: m["risk"] + float(name != "c"),
        )

    picks, rows = run(pool)
    assert picks == [pool[0], pool[2]]
    assert any(r.get("reason") == "parent_balance" for r in rows)
    with pytest.raises(ValueError, match="pool"):
        run([replace(pool[0], role="valid")])
    with pytest.raises(ValueError, match="Duplicate"):
        run([tr])
