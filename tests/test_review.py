"""Regression cases for calculator state, recorded evidence and model selection."""

import numpy as np
import pytest
from ase.build import molecule
from ase.calculators.emt import EMT

from compact_mlff.physics.water import validate_water
from compact_mlff.study.deploy import BundleCalculator
from compact_mlff.study.storage import inventory, read, write


def test_bundle_rechecks_metadata_and_constraints():
    a = molecule("H2")
    a.calc = BundleCalculator(
        dict(domain=dict(formula="H", periodic=False), model=dict(family="pair")), EMT()
    )
    a.get_forces()
    a.info["spin"] = 2
    with pytest.raises(ValueError):
        a.get_forces()
    a.info.clear()
    a.get_forces()
    from ase.constraints import FixAtoms

    a.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError):
        a.get_potential_energy()


@pytest.mark.parametrize("key", ["charge", "spin"])
def test_water_rejects_other_states(key):
    a = molecule("H2O")
    a.set_cell([10] * 3)
    a.pbc = True
    a.info[key] = 1
    with pytest.raises(ValueError):
        validate_water(a)


def test_charged_dipole_tracks_in_place_origin_change():
    pytest.importorskip("torch")
    from compact_mlff.science.polar import Polar, settings

    a = molecule("H2O")
    a.info.update(total_charge_e=1, spin=1, dipole_origin_A=np.zeros(3))
    a.calc = Polar(settings(a))
    mu = a.get_dipole_moment()
    a.info["dipole_origin_A"][0] = 1.0
    np.testing.assert_allclose(a.get_dipole_moment(), mu - [1, 0, 0], atol=1.0e-10)
    a.info["charge"] = 0
    with pytest.raises(ValueError):
        a.get_forces()


def test_neural_state_change_cannot_reuse_forces():
    pytest.importorskip("torch")
    from compact_mlff.auto import neural, search

    prior = dict(
        basis=dict(species=[1], cutoff=4.0, width=6),
        weights=[0.0] * 7,
        charges=None,
        periodic=False,
        state=dict(total_charge_e=0, spin=0),
    )
    model = neural.payload(
        neural.Residual(search.catalog(4.0, {})["radial-8"], prior).double()
    )
    a = molecule("H2")
    a.calc = neural.NeuralCalculator(model)
    a.get_forces()
    a.info["total_charge_e"] = 1
    with pytest.raises(ValueError):
        a.get_forces()


def test_reject_nonfinite_json(tmp_path):
    for value in ("NaN", "Infinity", "-Infinity", "1e400"):
        f = tmp_path / "row.json"
        f.write_text('{"ratio":' + value + "}")
        with pytest.raises(ValueError):
            read(f)


def test_inventory_rejects_internal_symlink(tmp_path):
    (tmp_path / "entry").write_text("record")
    (tmp_path / "alias").symlink_to("entry")
    with pytest.raises(ValueError):
        inventory(tmp_path)


def test_transfer_evidence_cannot_claim_qualification(tmp_path):
    from compact_mlff.science.transfer import verify

    write(
        tmp_path / "lock.json",
        dict(
            groups=[["a"], ["b"], ["c"]],
            scores={"local": 0.3},
            winner="local",
            training=["a"],
            tuning=["b"],
            validation=["c"],
        ),
    )
    write(
        tmp_path / "transfer.json",
        dict(
            winner="local",
            application_validated=True,
            scope="development",
            tuning={"local": 0.3},
            validation=0.4,
        ),
    )
    write(tmp_path / "model.json", dict(correction="local"))
    write(tmp_path / "CONTENTS.json", inventory(tmp_path))
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_skin_selection_checks_all_qualified_candidates():
    from compact_mlff.runtime.lammps import choose_skin

    rows = [
        dict(skin=s, median=v, position_A=0.0, velocity_delta=0.0)
        for s, v in zip((0.5, 0.3, 0.8), (100, 104, 105), strict=True)
    ]
    assert choose_skin(rows) == 0.8


@pytest.mark.parametrize(
    "field,value",
    [
        ("split", "confirmation"),
        ("subset", "test"),
        ("scope", "final"),
        ("group_id", "  "),
    ],
)
def test_direct_study_rejects_inconsistent_source(tmp_path, field, value):
    from ase.io import read as load
    from ase.io import write as export

    from compact_mlff.study.examples import initialize
    from compact_mlff.study.inputs import load_inputs

    root = tmp_path / "example"
    initialize(root, "demo")
    cfg = root / "study.yaml"
    import yaml

    pool = (
        root / next(iter(yaml.safe_load(cfg.read_text())["systems"].values()))["pool"]
    )
    atoms = load(pool, ":")
    atoms[0].info[field] = value
    export(pool, atoms)
    with pytest.raises(ValueError):
        load_inputs(cfg)


def test_unconverged_stored_reference():
    from ase.calculators.singlepoint import SinglePointCalculator

    from compact_mlff.study.methods import stored

    a = molecule("H2")
    a.calc = SinglePointCalculator(a, energy=0.0, forces=np.zeros((2, 3)))
    a.info["converged"] = False
    with pytest.raises(ValueError):
        stored(a, "rejected")


def test_cannot_write_replay_inside_evidence(tmp_path):
    from compact_mlff.runtime.guard import diagnose

    with pytest.raises(ValueError, match="outside"):
        diagnose(tmp_path, tmp_path / "nested")


def test_legacy_force_array_loaded_for_ase(tmp_path):
    import yaml
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read as load
    from ase.io import write as export

    from compact_mlff.study.examples import initialize
    from compact_mlff.study.inputs import load_inputs

    root = tmp_path / "stored"
    initialize(root, "demo")
    cfg = root / "study.yaml"
    p = yaml.safe_load(cfg.read_text())
    p.update(
        scope="development",
        target="ref",
        methods={"ref": dict(engine="stored", id="stored-morse", cost=1)},
    )
    p.pop("fidelity", None)
    p.pop("sampling", None)
    cfg.write_text(yaml.safe_dump(p))
    for system in p["systems"].values():
        for role in ("pool", "valid"):
            path = root / system[role]
            atoms = load(path, ":")
            for a in atoms:
                a.info.update(method="stored-morse", converged=True)
                a.new_array("force", np.zeros_like(a.positions))
                a.calc = SinglePointCalculator(a, energy=0.0)
            export(path, atoms)
    _, frames, _ = load_inputs(cfg)
    for f in frames:
        np.testing.assert_array_equal(f.atoms.get_forces(), 0.0)


def test_nonfinite_position_not_filtered_out_as_distant_neighbor():
    from compact_mlff.study.design import neighbors

    a = molecule("H2O")
    a.positions[2, 1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        neighbors(a, 3.0)


@pytest.mark.parametrize(
    "grid",
    [{42: {}}, {"bad": None}, {"bad": {"cutoff": True}}, {"bad": {"lr": "invalid"}}],
)
def test_reject_malformed_neural_grid(grid):
    from compact_mlff.auto.search import catalog

    with pytest.raises(ValueError):
        catalog(4.0, grid)


def test_backend_checks_actual_water_state_before_gpu(tmp_path):
    from compact_mlff.backends.base import (
        TrainedModelArtifact,
        UnsupportedFeature,
        prepare_water_md,
    )

    path = tmp_path / "weights"
    path.write_text("fixture")
    model = TrainedModelArtifact("nep", path, tmp_path, {})
    policy = dict(total_charge_e=0, ensemble="NVE", run_dir=str(tmp_path))
    a = molecule("H2O")
    a.set_cell([12] * 3)
    a.pbc = True
    a.info["spin"] = 2
    with pytest.raises(UnsupportedFeature):
        prepare_water_md("nep", model, a, policy)
