"""Budget, provenance and uncertainty checks for monitored MD."""

from pathlib import Path
import json
import os
import runpy
import pytest

from compact_mlff.runtime import campaign, revision
from compact_mlff.study.inputs import load_inputs
from compact_mlff.study.storage import write
from compact_mlff.study.chemistry import geometry_key

root = Path(__file__).resolve().parents[1]


def fixture(tmp_path):
    from compact_mlff import api

    make = runpy.run_path(str(root / "examples/portable.py"))["make"]
    source = tmp_path / "source"
    make(source, "solid")
    api.ingest(source / "recipe.json", source / "data")
    cfg, frames, _ = load_inputs(source / "data/study.yaml", check_engines=False)
    return cfg, [f for f in frames if f.role == "pool"]


def policy():
    return dict(
        study="source/data/study.yaml",
        auto="search",
        lmp="lmp",
        plugin="compactplugin.so",
        start="sample-pool-2",
        radius=0.0001,
        spread_meV_A=10000,
        steps=20,
        segments=2,
        temperature_K=50,
        epochs=4,
        max_labels=2,
        max_cost=4,
        reference=dict(
            engine="morse",
            cost=1,
            settings=dict(epsilon=0.05, r0=2.0, rho0=3.0, rcut1=1.4, rcut2=1.8),
        ),
    )


def test_campaign_boundaries(tmp_path):
    for i, extra in enumerate(
        [
            dict(steps=-1),
            dict(max_labels=0),
            dict(max_cost=0),
            dict(replicas=[0]),
            dict(holdout="x"),
        ]
    ):
        f = tmp_path / f"{i}.json"
        write(f, {**policy(), **extra})
        with pytest.raises(ValueError):
            campaign.config(f)
    assert not revision.improves(
        dict(ratio=0.8, systems={"a": {"ratio": 0.1}}),
        dict(ratio=0.7, systems={"a": {"ratio": 0.2}}),
    )


def test_acquisition_budget_and_group(tmp_path):
    cfg, frames = fixture(tmp_path)
    f = frames[0]
    file = tmp_path / "p.json"
    write(file, dict(policy(), max_labels=1))
    p = campaign.config(file)
    risk = revision.monitor(frames, cfg)
    assert not revision.inspect(f.atoms, f, risk, p)["trigger"]
    b = f.atoms.copy()
    b.positions[1, 0] += 0.025
    options = revision.propose(
        b, f, risk, p, [geometry_key(a.atoms) for a in frames], 17
    )
    assert len(options) > 1 and options[0][1]["source"] == "endpoint"
    assert all(a.calc is None and a.info["role"] == "proposal" for a, _ in options)
    book = revision.ledger(tmp_path, p, cfg, frames, None)
    frame = revision.acquire(book, b, f, risk)
    assert frame.parent == f.parent and frame.role == "pool"
    assert (
        revision.inspect(b, f, revision.monitor(frames + [frame], cfg), p)["novelty"]
        < 1e-9
    )
    with pytest.raises(ValueError, match="budget"):
        revision.acquire(book, options[1][0], f, risk)
    cfg["methods"][cfg["target"]]["id"] = "qe"
    with pytest.raises(ValueError, match="Morse"):
        revision.ledger(tmp_path, p, cfg, frames, None)


@pytest.mark.skipif(
    not os.environ.get("CMLFF_LMP"), reason="Requires MPI LAMMPS and plugin"
)
def test_campaign_restart_and_rollback(tmp_path):
    pytest.importorskip("torch")
    from compact_mlff.auto.workflow import automate

    fixture(tmp_path)
    p = policy()
    p.update(lmp=os.environ["CMLFF_LMP"], plugin=os.environ["CMLFF_PLUGIN"])
    automate(
        tmp_path / p["study"],
        tmp_path / p["auto"],
        dict(
            epochs=[1, 2],
            seeds=[17, 41],
            repeats=3,
            candidates=3,
            attempts=3,
            md=dict(steps=10, dt_fs=0.1, temperature_K=10),
            objective="memory",
        ),
    )
    file = tmp_path / "p.json"
    write(file, p)
    out = tmp_path / "run"
    result = campaign.run(file, out)
    assert result["label_calls"] == 2 and result["status"] == "COMPLETED"
    assert campaign.run(file, out, resume=True) == result
    file.write_text(json.dumps(dict(p, radius=1e-6)))
    rejected = campaign.run(file, tmp_path / "rejected")
    assert rejected["status"] == "ROLLBACK" and rejected["active"] == "initial.cmlff"
    (out / "round-0/md/restart.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed campaign"):
        campaign.audit(out)
