import importlib, json, runpy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from ase import Atoms, units
from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator
from ase.calculators.morse import MorsePotential
from compact_mlff import api
from compact_mlff.portable import adapters, registry
from compact_mlff.portable.ingest import convert
from compact_mlff.study.storage import read as load, inventory

examples = Path(__file__).resolve().parents[1] / "examples"
make = runpy.run_path(str(examples / "portable.py"))["make"]


def source(tmp_path, kind="solid"):
    root = tmp_path / "src"
    make(root, kind)
    return root, load(root / "recipe.json")


def prepare(root, cfg, name="data"):
    (root / "recipe.json").write_text(json.dumps(cfg))
    return api.ingest(root / "recipe.json", root / name)


@pytest.mark.parametrize("kind", ["solid", "ion"])
def test_lifecycle(tmp_path, kind):
    root, cfg = source(tmp_path, kind)
    data = root / "data"
    r = prepare(root, cfg)
    assert r["ready"] and r["records"] == prepare(root, cfg, "copy")["records"]
    policy = load(root / "policy.json")
    run = root / "run"
    api.run(data / "study.yaml", run)
    reg = root / "reg"
    first = api.promote(reg, run, data, policy)
    assert first["accepted"]
    a = read(data / "valid.extxyz")
    assert api.predict(reg, a)["decision"] == "supported"
    assert "forces_eV_A" not in api.predict(reg, a, require_interval=True)
    a[0].symbol = "He"
    assert api.predict(reg, a)["decision"] == "abstain"
    a = read(data / "pool.extxyz")
    a.positions[1, 0] = 0.6
    assert api.predict(reg, a)["decision"] == "abstain"
    before = inventory(reg / first["version"] / "model")
    # Different source bytes, same stored observations and validation.
    cfg["sources"][0].update(path="copy.traj", format="traj")
    write(root / "copy.traj", read(data / "pool.extxyz", index=":"))
    assert prepare(root, cfg, "v2")["ready"]
    api.run(root / "v2/study.yaml", root / "second")
    for spec in policy["checks"].values():
        spec["regression"] = 1.0e-6
    with pytest.raises(ValueError, match="Freeze"):
        api.promote(reg, root / "second", root / "v2", policy)
    second = api.promote(reg, root / "second", root / "v2", load(root / "policy.json"))
    assert second["accepted"] and second["version"] != first["version"]
    assert api.rollback(reg)["version"] == first["version"]
    assert inventory(reg / first["version"] / "model") == before
    (reg / first["version"] / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Modified"):
        api.predict(reg, a)


def test_guard():
    assert registry.compare(
        dict(strain={}, force_rmse={}),
        dict(
            strain=dict(value=2, passed=False), force_rmse=dict(value=0.1, passed=True)
        ),
        dict(force_rmse=dict(value=0.2), strain=dict(value=1)),
    ) == ["strain"]


@pytest.mark.parametrize(
    "error", ["units", "mapping", "conflict", "split", "convergence"]
)
def test_import_quarantine(tmp_path, error):
    root, cfg = source(tmp_path)
    s = cfg["sources"][0]
    if error == "units":
        s["units"] = "unknown"
    elif error == "mapping":
        s.update(atom_ids=[1, 2], force_ids=[2, 1])
    elif error == "convergence":
        del s["converged"]
    else:
        a = read(root / "pool.extxyz")
        if error == "split":
            a.info["role"] = "valid"
        else:
            a.calc.results["energy"] += 1
        write(root / "extra.extxyz", a)
        cfg["sources"].append(dict(s, path="extra.extxyz", role=a.info["role"]))
    result = prepare(root, cfg)
    assert result["quarantine"] and not result["ready"]
    if error == "conflict":
        assert "conflicting" in result["quarantine"][0]["reason"]
    (root / "data/manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed"):
        api.dataset(root / "data")


def test_stress_sign_and_dipole(tmp_path):
    root, cfg = source(tmp_path)
    s = cfg["sources"][0]
    a = read(root / "pool.extxyz")
    a.calc.results["stress"] = np.array([1.0, 0, 0, 0, 0, 0])
    s["strain_probe"] = dict(
        plus_eV=0.01 * a.get_volume(),
        minus_eV=-0.01 * a.get_volume(),
        step=0.01,
        axis=0,
    )
    assert convert(a, s, cfg).get_stress()[0] == 1
    a.calc.results["stress"] *= -1
    with pytest.raises(ValueError, match="stress sign"):
        convert(a, s, cfg)
    mol = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    mol.calc = SinglePointCalculator(
        mol, energy=-1.0, forces=np.zeros((2, 3)), dipole=np.ones(3)
    )
    del s["strain_probe"]
    assert np.allclose(
        convert(mol, dict(s, units="atomic", group="g"), cfg).get_dipole_moment(),
        units.Bohr,
    )


def test_gradient(tmp_path):
    root, cfg = source(tmp_path, "ion")
    (root / "raw.json").write_text(
        json.dumps(
            [
                dict(
                    symbols=["H", "H"],
                    positions=[[0, 0, 0], [2, 0, 0]],
                    energy=-1,
                    gradient=[[1, 0, 0], [-1, 0, 0]],
                    group_id="grad",
                )
            ]
        )
    )
    cfg["sources"] = [
        dict(cfg["sources"][0], format="pyscf-json", units="atomic", path="raw.json")
    ]
    prepare(root, cfg)
    a = read(root / "data/pool.extxyz")
    assert np.isclose(a.get_forces()[0, 0], -units.Hartree / units.Bohr)


@pytest.mark.parametrize("devices", [[], [0, 1]])
def test_preflight(tmp_path, monkeypatch, devices):
    root, cfg = source(tmp_path)
    prepare(root, cfg)
    mod = importlib.import_module("compact_mlff.portable.preflight")
    monkeypatch.setattr(
        mod,
        "hardware",
        lambda: dict(gpus=[dict(index=i, free_MiB=100) for i in devices]),
    )
    path = root / "engines.yaml"
    path.write_text("qe: {executable: absent}")
    report = api.preflight(root / "data", path, gpu=1)
    assert not report["calls"] and report["offline"]["ready"]
    actions = report["external"]["qe"]["actions"]
    assert any("GPU" in x for x in actions) == (not devices)
    assert any("Na" in x for x in actions)


def test_rdf_and_contact(tmp_path):
    root, cfg = source(tmp_path)
    cases = read(root / "valid.extxyz", index=":")
    checks = dict(
        force_rmse=dict(limit=0.01),
        contact=dict(pair=[0, 1], distance_A=1.6, limit=2),
        rdf=dict(
            ensemble="NVE",
            temperature_K=1,
            steps=3,
            seed=21,
            dt_fs=0.1,
            edges_A=[0, 1, 2.5],
            reference=[0, 1],
            uncertainty=[0.1, 1],
            limit=10,
        ),
    )
    assert all(
        x["passed"]
        for x in api.application_checks(
            MorsePotential(**cfg["settings"]), cases, checks
        ).values()
    )
    checks["rdf"]["uncertainty"] = [0, 0]
    with pytest.raises(ValueError, match="uncertainty"):
        api.application_checks(MorsePotential(**cfg["settings"]), cases, checks)


def test_extensions(tmp_path, monkeypatch):
    root, cfg = source(tmp_path, "ion")
    ns = runpy.run_path(str(examples / "adapters/portable_fixtures.py"))

    def entries(kind):
        return [
            SimpleNamespace(
                name="fixture",
                dist=SimpleNamespace(name="test", version="1"),
                value=kind,
                load=lambda: ns[kind],
            )
        ]

    monkeypatch.setattr(adapters, "entries", entries)
    for s in cfg["sources"]:
        s.update(format="adapter", adapter="fixture")
    assert prepare(root, cfg)["ready"]
    pool = read(root / "data/pool.extxyz", index=":")
    cases = read(root / "data/valid.extxyz", index=":")
    for kind in ("calculator", "trainer"):
        calc, _ = adapters.calculator(kind, "fixture", pool, cfg["settings"])
        result = api.application_checks(
            calc,
            cases,
            dict(
                force_rmse=dict(limit=1),
                net=dict(kind="adapter", adapter="fixture", limit=1e-9),
            ),
        )
        assert result["net"]["passed"]
        a = cases[0].copy()
        a.calc = calc
        e = a.get_potential_energy()
        a.translate([1, 1, 0])
        assert np.isclose(e, a.get_potential_energy())
    with pytest.raises(ValueError):
        adapters.calculator("trainer", "fixture", cases)
    with pytest.raises(ValueError):
        adapters.resolve("check", "missing")


def test_trajectory_and_proposal(tmp_path):
    root, cfg = source(tmp_path)
    dump = """ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0 8
0 8
0 8
ITEM: ATOMS id type x y z fx fy fz
1 1 0 0 0 1 0 0
2 2 2.3 0 0 -1 0 0
"""
    (root / "proposals.dump").write_text(dump)
    cfg["sources"].append(
        dict(
            role="proposal",
            group="proposal-stream",
            format="lammps-dump-text",
            path="proposals.dump",
            units="ase",
            elements=["Na", "Cl"],
        )
    )
    assert prepare(root, cfg)["ready"]
    a = read(root / "data/proposal.extxyz")
    assert a.calc is None and a.get_chemical_symbols() == ["Na", "Cl"]


def test_water_traj(tmp_path):
    root, cfg = source(tmp_path)
    cfg["method"] = "fixture"
    frames = []
    for i in range(4):
        a = Atoms(
            "OH2OH2",
            positions=[
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [3 + i * 0.1, 0, 0],
                [4 + i * 0.1, 0, 0],
                [3 + i * 0.1, 1, 0],
            ],
            cell=[9] * 3,
            pbc=True,
        )
        a.info.update(group_id="stream" if i < 3 else "independent")
        a.calc = SinglePointCalculator(a, energy=-1.0, forces=np.zeros((6, 3)))
        frames.append(a)
    for s, part in zip(cfg["sources"], [frames[:3], frames[3:]], strict=True):
        s.update(format="traj", path=s["role"] + ".traj")
        write(root / s["path"], part)
    assert prepare(root, cfg)["ready"]
    assert np.allclose(read(root / "data/pool.extxyz").positions, frames[2].positions)


def test_interruption(tmp_path, monkeypatch):
    import os, sys, subprocess

    root, cfg = source(tmp_path)
    prepare(root, cfg)
    subcode = """
from compact_mlff import api
from compact_mlff.study.methods import Ledger
from pathlib import Path
import os,sys
root=Path(sys.argv[1])
get=Ledger.get
def interrupt(self,*args):
    get(self,*args)
    os._exit(42)
Ledger.get=interrupt
api.run(root/'data/study.yaml',root/'run')
"""
    env = dict(os.environ, PYTHONPATH=str(Path(api.__file__).resolve().parents[1]))
    assert (
        subprocess.run([sys.executable, "-c", subcode, str(root)], env=env).returncode
        == 42
    )
    (verified,) = (root / "run/labels").rglob("verified.json")
    before = verified.read_bytes()
    api.run(root / "data/study.yaml", root / "run", resume=True)
    assert api.audit(root / "run")["verified"] and verified.read_bytes() == before
    assert len(list((root / "run/labels").rglob("verified.json"))) == 6


def test_gpu_collision(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.setenv("COMPACT_MLFF_ROOT", str(Path(__file__).resolve().parents[1]))
    from compact_mlff import resources

    monkeypatch.setattr(resources, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(resources, "_GPU_LOCK", tmp_path / "runs/gpu.lock")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with resources.gpu_session():
        with (
            resources.gpu_lease_path(0).open("a") as other,
            resources.gpu_lease_path(1).open("a") as second,
        ):
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
