"""Smoke tests for the standalone C ABI and the export boundary."""

from pathlib import Path
import shutil
import pytest
import numpy as np
from ase import Atoms
from compact_mlff.runtime import build, export_model, Native


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    if not shutil.which("cmake") or not shutil.which("c++"):
        pytest.skip("CMake and C++ required")
    return build(tmp_path_factory.mktemp("build"))


def sample():
    return Atoms(
        "HOH",
        positions=[[0, 0, 0], [0.98, 0.1, 0], [1.35, 0.99, -0.1]],
        cell=[[10, 0, 0], [1, 10, 0], [0, 0, 10]],
        pbc=True,
    )


def model(family="radial"):
    basis = dict(species=[1, 8], cutoff=4.0, width=12, embedded=False)
    prior = dict(
        weights=np.linspace(-1.0, 1.0, 37).tolist(),
        basis=basis,
        composition="H2O",
        state=dict(total_charge_e=0, spin=0),
        charges=None,
        periodic=True,
    )
    rng = np.random.default_rng(8)
    spec = dict(
        family=family, width=8, depth=2, radial=6, cutoff=3.5, repulsion=True, lr=0.001
    )

    def w(*shape):
        return rng.normal(0, 0.2, shape).tolist()

    weights = {
        "body.0.weight": w(8, 14 if family == "radial" else 26),
        "body.0.bias": w(8),
        "body.2.weight": w(8, 8),
        "body.2.bias": w(8),
        "output.weight": w(1, 8),
    }
    if family == "message":
        weights["update.0.weight"] = w(8, 16)
        weights["update.0.bias"] = w(8)
    return dict(prior=prior, weights=weights, spec=spec, precision="float64")


@pytest.mark.parametrize("family", ["radial", "angular", "message"])
def test_native(lib, tmp_path, family):
    m = model(family)
    path = tmp_path / "test.cmlff"
    export_model(m, path)
    a = sample()
    with Native(path, lib, threads=2) as calc:
        a.calc = calc
        f = a.get_forces()
        assert np.max(abs(f.sum(axis=0))) < 1e-10
        a.positions[0, 0] += 1e-5
        e = a.get_potential_energy()
        a.positions[0, 0] -= 2e-5
        assert abs(f[0, 0] + (e - a.get_potential_energy()) / 2e-5) < 1e-7
        a.positions[0] += a.cell[0] + [1e-5, 0, 0]
        np.testing.assert_allclose(f, a.get_forces(), atol=1e-10)
        a.positions[0] = a.positions[1]
        with pytest.raises(ValueError):
            a.get_forces()
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError):
        Native(path, lib)


@pytest.mark.parametrize("family", ["radial", "angular", "message"])
@pytest.mark.parametrize("size", [1.0, 0.38])
def test_reference(lib, tmp_path, family, size):
    pytest.importorskip("torch")
    from compact_mlff.auto.neural import NeuralCalculator

    a = sample()
    a.cell *= size
    m = model(family)
    path = tmp_path / "model.cmlff"
    export_model(m, path)
    a.calc = NeuralCalculator(m)
    e, f, s = a.get_potential_energy(), a.get_forces(), a.get_stress()
    for mode, tol in [("double", 1e-10), ("mixed", 1e-6), ("int8", 0.02)]:
        with Native(path, lib, mode=mode) as calc:
            a.calc = calc
            assert abs(a.get_potential_energy() - e) < tol
            np.testing.assert_allclose(a.get_forces(), f, atol=tol, rtol=0)
            np.testing.assert_allclose(a.get_stress(), s, atol=tol, rtol=0)


def test_compiled_selection(tmp_path, lib, monkeypatch):
    import runpy

    pytest.importorskip("torch").set_num_threads(1)
    from compact_mlff import api
    from compact_mlff.study.storage import read

    recipe = runpy.run_path(str(Path(__file__).parent / "test_auto.py"))
    cfg = recipe["inputs"](tmp_path / "input")
    monkeypatch.setenv("CMLFF_LIBRARY", str(lib))
    out = tmp_path / "auto"
    status = api.automate(cfg, out, dict(recipe["policy"], native_threads=2))
    assert api.verify_auto(out) == status
    rows = read(out / "finalists.json")["result"]["rows"]
    for row in rows:
        assert row["timing"]["engine"] == "native-cpu"
        assert row["timing"]["parity"]["passed"]
        assert len(row["timing"]["blocks"]) == 3


def test_domain(tmp_path, lib):
    m = model()
    a = sample()
    path = export_model(m, tmp_path / "m.cmlff")
    with Native(path, lib) as c:
        a.calc = c
        a.get_forces()
        a.info["spin"] = 1
        with pytest.raises(ValueError):
            a.get_forces()
        a.info.clear()
        a.cell *= 0.0
        with pytest.raises(ValueError):
            a.get_forces()
        a.cell = sample().cell
        a.numbers[:] = 1
        with pytest.raises(ValueError):
            a.get_forces()
    m["prior"]["charges"] = [0.0, 0.0]
    with pytest.raises(ValueError):
        export_model(m, tmp_path / "bad.cmlff")


def test_runtime_cli_integrity(tmp_path, lib, monkeypatch):
    pytest.importorskip("torch").set_num_threads(1)
    import runpy
    from compact_mlff import api
    from compact_mlff.runtime.qualification import qualify, verify_runtime
    from compact_mlff.study.storage import read, write, inventory

    recipe = runpy.run_path(str(Path(__file__).parent / "test_auto.py"))
    cfg = recipe["inputs"](tmp_path / "input")
    campaign = tmp_path / "search"
    assert api.automate(cfg, campaign, recipe["policy"])["winner"]
    out = tmp_path / "runtime"
    opts = dict(threads=[1], steps=10, blocks=3, repeats=3)
    result = qualify(cfg, campaign, lib, out, **opts)
    assert result["status"] == "PASS" and not result["application_validated"]
    assert qualify(cfg, campaign, lib, out, **opts, resume=True) == result
    changed = read(out / "runtime.json")
    changed["application_validated"] = True
    write(out / "runtime.json", changed, replace=True)
    write(out / "CONTENTS.json", inventory(out), replace=True)
    with pytest.raises(ValueError, match="summary"):
        verify_runtime(out)


def test_isolated(tmp_path, lib):
    m = model()
    m["prior"]["periodic"] = False
    path = export_model(m, tmp_path / "mol.cmlff")
    a = sample()
    a.pbc = False
    a.cell = None
    with Native(path, lib) as calc:
        a.calc = calc
        f = a.get_forces()
        a.positions[1, 0] += 0.00001
        e = a.get_potential_energy()
        a.positions[1, 0] -= 0.00002
        assert abs(f[1, 0] + (e - a.get_potential_energy()) / 0.00002) < 1.0e-7
        a.pbc = [True, False, True]
        with pytest.raises(ValueError):
            a.get_forces()
