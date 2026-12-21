"""Portable regression checks for ionic fitting, observables and evidence storage."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
from ase import Atoms

from compact_mlff.evaluation.liquid import liquid_profile
from compact_mlff.physics.contact_fit import contact_fit
from compact_mlff.physics.projection import grouped_path
from compact_mlff.study import storage


@pytest.mark.parametrize("folds", [[0, 1, np.nan], [[0], [1], [2]], ["A", "B", " "]])
def test_invalid_folds(folds):
    x = np.ones((3, 4, 1))
    with pytest.raises(ValueError, match="folds"):
        grouped_path(x, x, folds, 0.01)


def test_dependent_contact_inequalities():
    x = np.ones((2, 4, 1))
    y = np.zeros((2, 4))
    rows = np.ones((2, 1))
    w, b = contact_fit(x, y, 0.01, rows, np.array([0.0, -0.25]))
    assert w[0] == pytest.approx(0.5)
    assert b == pytest.approx(-0.5)
    with pytest.raises(ValueError, match="feasible"):
        contact_fit(x, y, 0.01, np.array([[1.0], [-1.0]]), np.zeros(2))


def test_streamed_rdf_matches_all_pairs():
    rng = np.random.default_rng(42)
    cell = [[10, 0, 0], [1, 11, 0], [1, 2, 12]]
    frames = [
        Atoms("MgCl2" * 4, cell=cell, pbc=True, scaled_positions=rng.random((12, 3)))
        for _ in range(3)
    ]
    data = liquid_profile(frames, cutoff=3, dt_fs=1, rmax=4, bins=8)
    distances = np.stack([a.get_all_distances(mic=True) for a in frames])
    edges = np.linspace(0, 4, 9)
    shell = 4 * np.pi / 3 * np.diff(edges**3) / frames[0].get_volume()
    z = np.array(frames[0].get_chemical_symbols())
    for pair, values in data["rdf"].items():
        a, b = pair.split("-")
        samples = distances[:, z == a][:, :, z == b]
        if a == b:
            i, j = np.triu_indices(sum(z == a), 1)
            samples = samples[:, i, j]
        np.testing.assert_allclose(
            values, np.histogram(samples, edges)[0] / (samples.size * shell)
        )
    for pair, values in data["coordination"].items():
        a, b = pair.split("-")
        counts = (distances[:, z == a][:, :, z == b] < 3).sum(-1) - int(a == b)
        np.testing.assert_allclose(values, np.bincount(counts.ravel()) / counts.size)


def test_competing_records(tmp_path, monkeypatch):
    path = tmp_path / "trial.json"
    barrier = Barrier(2, timeout=10)
    link = storage.os.link

    def contend(*args):
        barrier.wait()
        return link(*args)

    monkeypatch.setattr(storage.os, "link", contend)

    def publish(value):
        try:
            storage.write(path, value)
        except ValueError:
            return None
        return value

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, [1, 2]))
    assert results.count(None) == 1
    assert storage.read(path) in results
    assert list(tmp_path.iterdir()) == [path]


def test_reject_ambiguous_records(tmp_path):
    p = tmp_path / "data.json"
    p.write_text('{"ok":false,"ok":true}')
    with pytest.raises(ValueError, match="Duplicate"):
        storage.read(p)
    (tmp_path / "real").mkdir()
    (tmp_path / "real/file").touch()
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    with pytest.raises(ValueError, match="payload"):
        storage.local_payload(tmp_path, "alias/file")


def test_ase_pilot_cache_and_force(tmp_path):
    pytest.importorskip("torch")
    from compact_mlff.physics.mgcl2 import MgCl2Calculator

    root = (
        Path(__file__).resolve().parents[1] / "research/hybrid_v2/mg_campaign/evidence"
    )
    if not root.is_dir():
        pytest.skip("Research fixtures are available in a source checkout")
    path = root / "fits/cl_angular-combined/4.json"
    calc = MgCl2Calculator(path)
    row = storage.read(root / "training.json")["rows"][0]
    a = Atoms(
        numbers=row["numbers"], positions=row["positions"], cell=row["cell"], pbc=True
    )
    a.calc = calc
    f = a.get_forces()
    np.testing.assert_allclose(f.sum(0), 0.0, atol=1e-8)
    a.info["charge"] = 1
    with pytest.raises(ValueError, match="Charged"):
        a.get_forces()
    a.info.clear()
    h = 1e-4
    a.positions[0, 0] += h
    plus = a.get_potential_energy()
    a.positions[0, 0] -= 2 * h
    minus = a.get_potential_energy()
    assert -(plus - minus) / (2 * h) == pytest.approx(f[0, 0], abs=2e-6)
    a.pbc = False
    with pytest.raises(ValueError, match="periodic"):
        a.get_forces()
    bundle = storage.read(path)
    bundle["fit"]["weights"].pop()
    storage.write(tmp_path / "broken.json", bundle)
    with pytest.raises(ValueError, match="coefficient"):
        MgCl2Calculator(tmp_path / "broken.json")
