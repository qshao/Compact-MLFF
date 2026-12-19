import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from compact_mlff.runtime import guard


def test_prediction_and_reactive_policy():
    a = Atoms("OHOH", positions=[[0, 0, 0], [1, 0, 0], [2.7, 0, 0], [3.65, 0, 0]])
    b = a.copy()
    b.positions[1, 0] = 1.18
    fixed = guard.settings({})
    report = guard.inspect(a, a, b, fixed)
    assert report["warning"] and report["atom"] == 1
    assert not guard.inspect(a, a, b, guard.settings({"mode": "reactive"}))["warning"]
    trial = guard.shift(b, report, 0.03)
    assert np.isclose(trial.positions[1, 0], 1.21)
    assert trial.calc is None


def test_pbc_bonds():
    a = molecule("H2O")
    a.set_cell([10] * 3)
    a.pbc = True
    b = a.copy()
    b.positions[1, 0] += 10
    r = guard.inspect(a, a, b, guard.settings({}))
    assert not r["warning"] and r["bonds"] == 2
    with pytest.raises(ValueError):
        guard.settings({"mode": "maybe"})


def test_transfer_state_and_gradient():
    from compact_mlff.science.transfer import Transfer, features, identify

    a = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    spec = dict(
        species=[1, 8],
        cutoff=4.0,
        width=6,
        periodic=False,
        states=[[0, 0], [1, 1]],
        correction="local",
    )
    e, f = features(a, spec)
    spec["weights"] = np.linspace(-0.1, 0.1, len(e)).tolist()
    a.calc = Transfer(spec)
    first = a.get_potential_energy()
    a.info.update(total_charge_e=1, spin=1)
    assert first != a.get_potential_energy()
    force = a.get_forces()[1, 0]
    a.positions[1, 0] += 1e-5
    plus = a.get_potential_energy()
    a.positions[1, 0] -= 2e-5
    assert force == pytest.approx((a.get_potential_energy() - plus) / 2e-5, abs=1e-6)
    a.info["spin"] = 0
    with pytest.raises(ValueError):
        a.get_forces()
    assert identify(molecule("H2O")) == "molecular"
    assert (
        identify(
            Atoms("NaCl", cell=[6] * 3, pbc=True, positions=[[0, 0, 0], [2, 0, 0]])
        )
        == "ionic_candidate"
    )


def test_response_derivative():
    pytest.importorskip("torch")
    from compact_mlff.science.transfer import correction

    a = molecule("H2O")
    p = dict(cutoff=4.0, correction="responsive")
    force = correction(a, p)[1][1, 1]
    a.positions[1, 1] += 1.0e-5
    e = correction(a, p)[0]
    a.positions[1, 1] -= 2.0e-5
    assert force == pytest.approx((correction(a, p)[0] - e) / 2e-5, abs=1.0e-6)


@pytest.mark.parametrize("family", ["radial", "angular", "message"])
def test_prune(family):
    pytest.importorskip("torch")
    from compact_mlff.auto import neural, search

    spec = search.catalog(4.0, {})[family + "-16"]
    prior = dict(
        basis=dict(species=[1], cutoff=4.0, width=6),
        weights=[0.0] * 7,
        charges=None,
        periodic=False,
        state={},
    )
    model = neural.payload(neural.Residual(spec, prior).double())
    small = neural.prune(model)
    assert small["spec"]["width"] == 12 and spec["width"] == 16
    a = molecule("H2")
    a.calc = neural.NeuralCalculator(small)
    assert np.isfinite(a.get_forces()).all()
    assert neural.breakdown(a.calc, a)["ms"]["energy_forces"] > 0


def test_skin_gate():
    from compact_mlff.runtime.lammps import choose_skin

    rows = [
        dict(skin=0.5, median=10),
        dict(skin=0.3, median=19, position_A=0.1, velocity_delta=0.0),
        dict(skin=0.8, median=11, position_A=0.0, velocity_delta=0.0),
    ]
    assert choose_skin(rows) == 0.8
    rows[-1]["median"] = 10.2
    assert choose_skin(rows) == 0.5


def test_utility_policy():
    from compact_mlff.auto.search import pareto, utility
    from compact_mlff.auto.workflow import settings

    with pytest.raises(ValueError):
        settings(dict(objective="utility"))
    rows = [
        dict(name=k, ratio=v, p95_ms=t, bytes=1024, peak_gpu_bytes=0, rejected=r)
        for k, v, t, r in [
            ("a", 0.4, 1, []),
            ("b", 0.1, 4, []),
            ("c", 0.01, 1, ["compression"]),
        ]
    ]
    for row in rows:
        row["utility"] = utility(row)
    assert pareto(rows)["recommendations"]["utility"] == "b"


def test_diagnosis_integrity(tmp_path):
    from compact_mlff.study.storage import inventory, write

    p = tmp_path / "diagnosis.json"
    write(
        p,
        dict(
            rows=[dict(step=25, score=1.1, warning=True)],
            first_warning=25,
            live_calls=0,
        ),
    )
    write(tmp_path / "CONTENTS.json", inventory(tmp_path))
    assert guard.verify(tmp_path)["steps"] == 25
    p.write_text("{}")
    with pytest.raises(ValueError):
        guard.verify(tmp_path)
