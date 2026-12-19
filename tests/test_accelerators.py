"""Numerical guardrails for optional acceleration. No CUDA dependency."""

import numpy as np
from ase import Atoms
from ase import units
import pytest
from compact_mlff.physics.cupotential import whole_water, compare, summarize
from compact_mlff.cli import build_parser


def test_whole_before_replication():
    a = Atoms(
        "OH2",
        positions=[[11.9, 0, 0], [0.85, 0, 0], [11.6, 11.1, 0]],
        cell=[12] * 3,
        pbc=True,
    )
    original = a.positions.copy()
    b, groups = whole_water(a, 2)
    assert len(groups) == 8 and len(b) == 24
    for o, h1, h2 in groups:
        np.testing.assert_allclose(
            b.get_distances(o, [h1, h2]), a.get_distances(0, [1, 2], mic=True)
        )
    np.testing.assert_array_equal(a.positions, original)
    a.positions[2] = a.positions[0]
    with pytest.raises(ValueError):
        whole_water(a, 2)


def observation(ms, f=0.0, e=0.0):
    return dict(
        versions={"nv": "test"},
        rows=[
            dict(
                median_ms=[ms] * 3,
                energy=[e],
                forces=[[[0.0, 0.0, f], [0.0, 0.0, 0.0]]],
            )
        ],
    )


limits = dict(energy_eV_atom=1e-7, force_eV_A=1e-6)


def test_speed_cannot_override_accuracy():
    ref = observation(5)
    fast = observation(1, 1.0, 2.0)
    result = summarize(
        {"double": ref, "matched": ref, "mixed": ref, "cupotential": fast}, limits
    )
    stats = result["comparisons"]["cupotential"]
    assert result["selected"] == "double" and not result["application_validated"]
    assert stats["faster_all_blocks"] and not stats["within_tolerance"]
    assert stats["max_force_eV_A"] == pytest.approx(units.kJ / units.mol / 10)
    assert stats["max_energy_eV_atom"] == pytest.approx(units.kJ / units.mol)
    assert compare(ref, ref, limits)["within_tolerance"]
    with pytest.raises(ValueError):
        compare(ref, observation(1, np.nan), limits)


def test_command_is_opt_in():
    cli = build_parser()
    args = cli.parse_args(
        "study cupotential study.yaml out --gpu 1 --study campaign --python plugin-python".split()
    )
    assert args.gpu == 1 and args.replicate == 1
    with pytest.raises(SystemExit):
        cli.parse_args(
            "study cupotential study.yaml out --gpu 1 --study campaign".split()
        )


def test_pme_exceptions_follow_wrapping():
    pytest.importorskip("openmm")
    from compact_mlff.physics.openmm_water import OpenMMWater, OpenMMWaterRecipe

    a = Atoms(
        "OH2",
        positions=[[11.9, 0, 0], [0.85, 0, 0], [11.6, 11.1, 0]],
        cell=[12] * 3,
        pbc=True,
    )
    b, _ = whole_water(a)
    calc = OpenMMWater(OpenMMWaterRecipe(platform="Reference"))
    try:
        x = calc.evaluate(a)
        y = calc.evaluate(b)
        assert abs(x.energy_eV - y.energy_eV) < 1.0e-9
        np.testing.assert_allclose(
            x.forces_eV_per_A, y.forces_eV_per_A, atol=1.0e-8, rtol=0
        )
    finally:
        calc.close()


def test_reference_is_never_a_speed_control():
    ref = observation(1)
    ref["platform"] = "Reference"
    ref["rows"][0]["median_ms"] = []
    result = compare(ref, observation(2), limits)
    assert result["within_tolerance"]
    assert result["median_speed_ratio"] is None and result["faster_all_blocks"] is None
