from collections import Counter

import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.io import read as structures
from ase.io import write as export

from compact_mlff.study import generation, methods, models
from compact_mlff.study.inputs import geometry_key, initialize, load_inputs
from compact_mlff.study.report import audit
from compact_mlff.study.run import run
from compact_mlff.study.storage import read


@pytest.fixture
def demo(tmp_path):
    folder = tmp_path / "input"
    generation.example(folder)
    path = folder / "generation.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["generation"].update(attempts=64, keep=6)
    return path, cfg, tmp_path / "generated"


def save(path, cfg):
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def test_repeatable_geometry_only(demo, monkeypatch):
    path, cfg, out = demo

    def fail(*args, **kwargs):
        pytest.fail("Generation should never initialize a calculator or ledger")

    for obj, key in [
        (methods, "reference_engine"),
        (methods.Ledger, "get"),
        (models, "train"),
        (models, "calculator"),
        (Atoms, "get_potential_energy"),
        (Atoms, "get_forces"),
    ]:
        monkeypatch.setattr(obj, key, fail)
    save(path, cfg)
    generation.generate(path, out)
    assert generation.verify_generation(out)["selected"] == 12
    alternate = out.parent / "other"
    generation.generate(path, alternate)
    assert read(out / "CONTENTS.json") == read(alternate / "CONTENTS.json")
    rows = read(out / "generation.json")["rounds"]
    assert all(
        Counter(r["mode"] for r in h["selected"]) == dict(explore=2, exploit=2, stress=2)
        for h in rows
    )
    frames = structures(out / "water-pool.extxyz", index=":")
    assert all(a.calc is None and a.info["group_id"] == "example-water-dimer" for a in frames)
    for i, a in enumerate(frames):
        for b in frames[:i]:
            if len(a) == len(b):
                assert np.max(abs(geometry_key(a) - geometry_key(b))) > 1e-5
    (out / "water-pool.extxyz").write_text("")
    with pytest.raises(ValueError, match="changed"):
        generation.verify_generation(out)


@pytest.mark.parametrize("op", sorted(generation.OPERATIONS))
def test_operation(demo, op):
    path, cfg, out = demo
    p = cfg["generation"]
    p.update(operations=[op], attempts=16, keep=2, sizes=[3] if op == "pack" else [1])
    seed = path.parent / "seed.extxyz"
    a = structures(seed)
    if op in ("strain", "interface"):
        a.set_cell([12] * 3)
        a.center()
        a.pbc = True
        if op == "interface":
            a.positions[:3, 2] = 1.5
            a.positions[3:, 2] = 10.5
    if op == "torsion":
        # Non-collinear four-carbon chain with a rotatable central bond.
        a = Atoms("CCCC", positions=[[0, 0, 0], [1.5, 0, 0], [2.1, 1.4, 0], [3.6, 1.4, 0.1]])
        a.info.update(role="pool", group_id="chain")
        p["blocks"]["water"] = [4]
    export(seed, a)
    save(path, cfg)
    generation.generate(path, out)
    assert generation.verify_generation(out)["selected"] > 0
    b = structures(out / "water-pool.extxyz")
    assert b.info["operation"] == op
    if op == "interface":
        assert b.cell[2, 2] > a.cell[2, 2]
    if op == "strain":
        assert b.get_volume() != a.get_volume()
    if op == "pack":
        assert len(b) == 9
    if op == "cluster":
        assert len(b) == 3


@pytest.mark.parametrize(
    "case", ["role", "group", "blocks", "operations", "sizes", "reserved", "unknown"]
)
def test_reject_invalid_seeds(demo, case):
    path, cfg, out = demo
    seed = path.parent / "seed.extxyz"
    a = structures(seed)
    if case == "role":
        a.info["role"] = "valid"
    elif case == "group":
        del a.info["group_id"]
    elif case == "reserved":
        cfg["systems"]["water"]["pool"] = "reserved.extxyz"
    elif case == "blocks":
        cfg["generation"]["blocks"]["water"] = [4]
    elif case == "sizes":
        cfg["generation"]["sizes"] = [-1]
    elif case == "operations":
        cfg["generation"]["operations"] = ["unknown"]
    elif case == "unknown":
        cfg["generation"]["keep_all"] = True
    export(seed, a)
    save(path, cfg)
    with pytest.raises(ValueError):
        generation.generate(path, out)
    assert not out.exists()


def test_all_rejected(demo):
    path, cfg, out = demo
    cfg["generation"].update(operations=["compress"], min_contact_A=5)
    save(path, cfg)
    assert generation.generate(path, out)["status"] == "NO_ADMISSIBLE_PROPOSALS"
    assert generation.verify_generation(out)["selected"] == 0
    assert not list(out.glob("*.extxyz"))


def test_iterative_study_uses_only_selected_points(tmp_path):
    directory = tmp_path / "demo"
    initialize(directory, "demo")
    config = directory / "study.yaml"
    cfg = yaml.safe_load(config.read_text())
    cfg.pop("sampling")
    for system in cfg["systems"].values():
        path = directory / system["pool"]
        export(path, structures(path, index=":2"))
    cfg["generation"] = dict(
        blocks=dict(argon1=[1], argon2=[1]),
        operations=["coordinate", "translate", "compress"],
        attempts=48,
        keep=6,
        min_contact_A=1.0,
    )
    save(config, cfg)
    out = tmp_path / "output"
    run(config, out)
    assert audit(out)["calls"] == 16
    history = read(out / "report.json")["history"]
    assert len(history) == 3
    assert all(h["generation"]["label_calls"] == 0 for h in history[:2])
    assert all("-geo-" in p["id"] for h in history for p in h["acquired"])
    assert len(list(out.glob("labels/*/*-geo-*/verified.json"))) == 4
    assert (out / "iteration-1/generation.json").exists()
    cfg["scope"] = "development"
    cfg["methods"] = dict(reference=dict(engine="stored", cost=1, id="mock"))
    save(config, cfg)
    with pytest.raises(ValueError):
        load_inputs(config)


def test_empty_vacuum_does_not_add_coverage(demo):
    path, cfg, out = demo
    seed = path.parent / "seed.extxyz"
    a = structures(seed)
    a.set_cell([12] * 3)
    a.center()
    a.pbc = True
    export(seed, a)
    cfg["generation"].update(attempts=8, operations=["interface"])
    save(path, cfg)
    assert generation.generate(path, out)["selected"] == 0
    assert read(out / "generation.json")["rounds"][0]["rejected"] == {"duplicate": 8}


def test_compression_contact_guard(demo):
    path, cfg, out = demo
    cfg["generation"].update(operations=["compress"], modes=["stress"], contacts_A={"O-O": 2.45})
    save(path, cfg)
    generation.generate(path, out)
    assert read(out / "generation.json")["rounds"][0]["rejected"]["pair_contact"] > 0
    for a in structures(out / "water-pool.extxyz", index=":"):
        assert 2.45 - 1e-7 <= a.get_distance(0, 3) < 2.9
