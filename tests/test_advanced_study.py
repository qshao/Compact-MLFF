import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.build import molecule
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from compact_mlff.study import control, evidence, generation, interface, models, network
from compact_mlff.study.chemistry import compatible
from compact_mlff.study.deploy import open_model
from compact_mlff.study.fidelity import Router
from compact_mlff.study.inputs import domain, initialize, load_inputs
from compact_mlff.study.methods import Ledger, fingerprints
from compact_mlff.study.report import audit
from compact_mlff.study.run import run
from compact_mlff.study.storage import read as record


def save(path, cfg):
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


@pytest.fixture
def advanced(tmp_path):
    p = tmp_path / "input"
    interface.adaptive(p)
    path = p / "study.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["search"].update(trials=2, md_steps=1)
    cfg["generation"].update(attempts=32)
    save(path, cfg)
    return path, cfg, tmp_path / "output"


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("depth", [1, 3])
def test_angular_gradients(periodic, depth):
    a = molecule("CH3CH2OH")
    a.set_cell([8] * 3)
    a.pbc = periodic
    spec = dict(
        seed=124, width=8, radial=5, depth=depth, species=[1, 6, 8], angular=True, cutoff=4.3
    )
    layers = network.weights(spec)
    e, f = network.features(a, spec, layers)
    np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-10)
    h = 1e-5
    for i, k in [(1, 0), (2, 1), (5, 2)]:
        ap, am = a.copy(), a.copy()
        ap.positions[i, k] += h
        am.positions[i, k] -= h
        diff = (network.features(am, spec, layers)[0] - network.features(ap, spec, layers)[0]) / (
            2 * h
        )
        np.testing.assert_allclose(f[i, k], diff, atol=1e-8)
    a.rotate(21, "z", rotate_cell=True)
    np.testing.assert_allclose(e, network.features(a[::-1], spec, layers)[0], atol=1e-10)


def test_empty_cutoff():
    spec = dict(seed=124, width=4, radial=5, depth=2, species=[1], angular=True, cutoff=2.0)
    e, f = network.features(
        Atoms("HH", positions=[[0, 0, 0], [3, 0, 0]]), spec, network.weights(spec)
    )
    assert np.isfinite(e).all() and not f.any()


def test_adaptive_end_to_end(advanced):
    path, cfg, out = advanced
    run(path, out)
    result = record(out / "report.json")
    assert audit(out)["calls"] <= cfg["budget"]["max_calls"]
    assert result["cost"] <= cfg["convergence"]["max_cost"]
    h = result["history"]
    assert (
        h[0]["generation"]["targeting"]["uncovered_with_shortlist"]
        <= h[0]["generation"]["targeting"]["uncovered_before"]
    )
    assert all(
        m["profile"]["ms"] > 0 and m["profile"]["workspace_bytes"] > 0 for m in h[0]["models"]
    )
    assert h[-1]["fidelity"]["checks"]
    assert "Gain per cost" in (out / "report.html").read_text()


def test_resumed_adaptive(advanced, monkeypatch):
    path, cfg, out = advanced
    old = Ledger.get

    def interrupt(self, frame, name):
        if len(self.used) == 17:
            raise RuntimeError("interrupted")
        return old(self, frame, name)

    with monkeypatch.context() as m:
        m.setattr(Ledger, "get", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            run(path, out)
    run(path, out, resume=True)
    assert audit(out)["verified"]


def test_delta_failure_escalates(advanced):
    path, _, out = advanced
    cfg, frames, _ = load_inputs(path)
    anchors, _ = control.initial(cfg, frames)
    ledger = Ledger(out, cfg, None, fingerprints(cfg, out, None))
    router = Router(cfg, ledger, anchors)
    assert router.safe
    additional = [f for f in frames if f.role == "pool" and f not in anchors]
    router.spec["radius"] = 100
    router.spec["audit_every"] = 2
    router.apply(additional[0], router.route(additional[0], 0))
    assert router.route(additional[1], 0)["paired"]
    cfg["methods"]["approximate"]["settings"]["epsilon"] *= 3
    router.apply(additional[1], router.route(additional[1], 0))
    assert not router.safe
    assert router.route(additional[2], 0)["method"] == cfg["target"]
    labels, snapshot = router.snapshot(anchors + additional[:2])
    assert additional[0].id not in labels and snapshot["sources"][additional[0].id]["excluded"]


def test_maximum_cost(advanced):
    path, cfg, out = advanced
    _, _, plan = load_inputs(path)
    cfg["convergence"]["max_cost"] = plan["initial_cost"]
    save(path, cfg)
    run(path, out)
    result = record(out / "report.json")
    assert result["stop"] == "COST_LIMIT" and result["cost"] == plan["initial_cost"]
    cfg["convergence"]["max_cost"] -= 1
    save(path, cfg)
    with pytest.raises(ValueError, match="Initial"):
        load_inputs(path)


def test_plateau_stop(advanced):
    path, cfg, out = advanced
    cfg["convergence"].update(patience=1, min_gain_per_cost=1.0e9)
    save(path, cfg)
    run(path, out)
    assert record(out / "report.json")["stop"] == "DIMINISHING_RETURNS"


def test_cap_no_match(advanced):
    path, cfg, out = advanced
    cfg["search"]["max_bytes"] = 1
    cfg["budget"]["rounds"] = 1
    save(path, cfg)
    run(path, out)
    assert audit(out)["winner"] is None


def test_latency_objective():
    rows = [
        dict(
            name=str(i),
            iteration=0,
            bytes=n,
            passed=passed,
            worst_ratio=0.1,
            profile=dict(objective="latency", ms=time),
        )
        for i, (n, passed, time) in enumerate([(20, True, 1), (10, True, 2), (4, False, 0.01)])
    ]
    assert models.smallest(rows) == rows[0]


def test_states():
    a = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]])
    a.info.update(total_charge_e=-1, spin=0)
    assert domain(a, dict(charge=-1, spin=0))["formula"] == "HO"
    with pytest.raises(ValueError):
        domain(a, dict(charge=-1, spin=1))
    a.info.update(total_charge_e=0, spin=1)
    assert domain(a, dict(charge=0, spin=1))
    with pytest.raises(ValueError):
        domain(a)


def test_mixed_composition(advanced):
    path, cfg, out = advanced
    cfg.pop("generation")
    cfg.pop("convergence")
    cfg.pop("models")
    cfg["chemistry"] = dict(variable_composition=True)
    cfg["methods"]["approximate"]["settings"].update(r0=1.5)
    cfg["methods"]["reference"]["settings"].update(r0=1.5)
    cfg["accuracy"].update(energy_meV_atom=1e9, force_meV_A=1e9, worst_meV_A=1e9)
    cfg["budget"].update(stop_when_met=True)
    cfg["search"].update(objective="latency", widths=[8, 16])
    cfg["search"].pop("drift_meV_atom")
    cfg["search"].pop("md_steps")
    rng = np.random.default_rng(8)
    for key, formula in zip(cfg["systems"], ["H2O", "CH3CH2OH"], strict=True):
        for role in ("pool", "valid"):
            data = []
            for j in range(3 if role == "pool" else 1):
                a = molecule(formula)
                a.info = dict(role=role, group_id=key + role)
                a.positions += rng.normal(scale=0.01, size=a.positions.shape)
                data.append(a)
            write(path.parent / cfg["systems"][key][role], data)
    save(path, cfg)
    run(path, out)
    assert audit(out)["winner"]["profile"]["objective"] == "latency"
    with open_model(out / "model") as calc:
        for name in ("H2O", "CH3CH2OH"):
            a = molecule(name)
            a.calc = calc
            assert np.isfinite(a.get_forces()).all()
        assert not compatible(molecule("CH4"), calc.passport["domain"])


def test_targeting_uses_probes(tmp_path):
    folder = tmp_path / "seed"
    generation.example(folder)
    cfg = yaml.safe_load((folder / "generation.yaml").read_text())
    cfg["generation"].update(
        adaptive=True, attempts=64, keep=4, operations=["compress", "stretch", "rotate"]
    )
    cfg["systems"]["water"]["probe"] = "probe.extxyz"
    cfg["radius"] = 0.01
    a = read(folder / "seed.extxyz")
    a.positions[3:, 0] -= 0.4
    a.info = dict(role="probe", group_id="separate")
    write(folder / "probe.extxyz", a)
    save(folder / "generation.yaml", cfg)
    generation.generate(folder / "generation.yaml", tmp_path / "selected")
    h = record(tmp_path / "selected/generation.json")["rounds"]
    assert h[0]["targeting"]["probabilities"] != h[1]["targeting"]["probabilities"]
    assert not any(row["group_id"] == "separate" for step in h for row in step["selected"])


def test_post_selection_and_replay(tmp_path):
    folder = tmp_path / "original"
    initialize(folder, "demo")
    path = folder / "study.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg.pop("sampling")
    cfg["systems"].pop("argon2")
    cfg["methods"] = dict(reference=dict(engine="stored", cost=1, id="fixture"))
    cfg["scope"] = "development"
    for role in ("pool", "valid"):
        xyz = folder / cfg["systems"]["argon1"][role]
        frames = read(xyz, index=":")
        for a in frames:
            a.info["method"] = "fixture"
            a.calc = SinglePointCalculator(a, energy=-1.0, forces=np.zeros((len(a), 3)))
        write(xyz, frames)
    save(path, cfg)
    out = tmp_path / "study"
    run(path, out)
    summary = evidence.benchmark(path, tmp_path / "replay", [1, 2])
    assert set(summary) == {"adaptive", "committee", "diversity", "random"}
    original = path.read_bytes()
    # Two calibration and two validation frames at two cost units each.
    cfg["convergence"] = {"max_cost": 10}
    save(path, cfg)
    evidence.benchmark(path, tmp_path / "bounded", [1, 2])
    protocol = record(tmp_path / "bounded/protocol.json")
    assert protocol["additions"] == 1 and protocol["total_cost_per_arm"] == 10
    assert evidence.verify(tmp_path / "bounded")["verified"]
    cfg["convergence"]["max_cost"] = 8
    save(path, cfg)
    with pytest.raises(ValueError, match="acquisition"):
        evidence.benchmark(path, tmp_path / "exhausted", [1, 2])
    path.write_bytes(original)
    a = Atoms("Ar2", positions=[[0, 0, 0], [2.89, 0, 0]])
    a.info = dict(role="confirmation", group_id="external", method="fixture", system="argon1")
    a.calc = SinglePointCalculator(a, energy=-1.0, forces=np.zeros((len(a), 3)))
    xyz = tmp_path / "check.extxyz"
    write(xyz, a)
    assert evidence.confirm(path, out, xyz, tmp_path / "comparison")["status"] == "MET_LIMITS"
    a.info["group_id"] = "argon1-pool"
    write(xyz, a)
    with pytest.raises(ValueError, match="confirmation"):
        evidence.confirm(path, out, xyz, tmp_path / "comparison2")


def test_local_editor_escaping(advanced):
    path, cfg, out = advanced
    cfg["systems"]["argon1"]["pool"] = "</script><script>alert(1)</script>"
    save(path, cfg)
    interface.editor(path, out)
    assert "</script><script>" not in out.read_text()


def test_uncovered_system_priority(advanced):
    path, _, out = advanced
    cfg, frames, _ = load_inputs(path)
    anchors, _ = control.initial(cfg, frames)
    ledger = Ledger(out, cfg, None, fingerprints(cfg, out, None))
    pool = [f for f in frames if f.role == "pool" and f not in anchors]
    validation = [f for f in frames if f.role == "valid"]
    for f in validation:
        if f.system == "argon1":
            f.x = anchors[0].x
        else:
            f.x = f.x + 10.0
    picks = control.allocate(
        cfg,
        ledger,
        anchors,
        pool,
        validation,
        dict(argon1=1.0, argon2=1.0),
        dict(argon1=1.0, argon2=1.0),
        dict(argon1=1.0e6, argon2=1.0),
        cfg["target"],
        None,
    )
    assert picks and all(p["system"] == "argon2" for p in picks)


def test_revoked_eligibility():
    def fit(i):
        return dict(
            models=[dict(iteration=i, bytes=i + 1, worst_ratio=0.1, passed=True, name=f"n{i}")],
            coverage={"water": 0.9},
            fidelity={"safe": True, "sources": {}},
        )

    first, second = fit(0), fit(1)
    first["fidelity"]["sources"]["a"] = dict(reason="corrected")
    assert models.eligible([first, second], {})["iteration"] == 0
    second["fidelity"]["safe"] = False
    assert models.eligible([first, second], {})["iteration"] == 1
    assert models.eligible([first, second], {"convergence": {"coverage": 1.0}}) is None


def test_portable_mixture_template(tmp_path):
    folder = tmp_path / "example"
    interface.mixture(folder)
    cfg, frames, plan = load_inputs(folder / "study.yaml")
    assert plan["scope"] == "SYNTHETIC_TEST_ONLY" and not plan["gpu"]
    assert len({f.x.shape[1] for f in frames}) == 1
    assert len(plan["domain"]["compositions"]) == 3


def test_confirmation_screen_includes_md_and_proposals(advanced):
    path, cfg, out = advanced
    cfg["sampling"] = dict(
        dt_fs=0.1,
        stride=2,
        frames=2,
        max_displacement_A=0.2,
        temperature_K={"argon1": 90, "argon2": 100},
    )
    cfg["budget"]["rounds"] = 1
    save(path, cfg)
    run(path, out)
    _, frames, _ = load_inputs(path)
    geometries = list(evidence.development_geometries(out, frames))
    assert len(geometries) == len(frames) + cfg["generation"]["keep"] + 2


def test_browser_json_roundtrip(advanced):
    import json

    path, cfg, _ = advanced
    edited = path.with_suffix(".json")
    cfg["budget"]["calibration"] = 4
    cfg["search"]["objective"] = "latency"
    edited.write_text(json.dumps(cfg).replace("1e-06", "1e-6"))
    result, _, plan = load_inputs(edited)
    assert result["convergence"]["min_gain_per_cost"] == 1e-6
    assert plan["initial_calls"] == 20
    edited.write_text('{"seed":1,"seed":2}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        load_inputs(edited)
