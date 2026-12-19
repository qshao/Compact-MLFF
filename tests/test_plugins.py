from types import SimpleNamespace

import pytest
import yaml

from compact_mlff import plugins
from compact_mlff.study.inputs import initialize
from compact_mlff.study.report import audit
from compact_mlff.study.run import run
from compact_mlff.study.storage import read, verify


def register(monkeypatch, callback):
    ep = SimpleNamespace(
        name="demo",
        value="demo:score",
        dist=SimpleNamespace(name="demo", version="1"),
        load=lambda: callback,
    )
    monkeypatch.setattr(plugins, "_entries", lambda stage: [ep])
    return ep


def score(c):
    if c.stage == "reference":
        return float(c.metrics["target"])
    if c.stage == "model":
        return c.metrics["bytes"]
    return c.metrics["default_score"] + 10


def test_plugin_run(tmp_path, monkeypatch):
    register(monkeypatch, score)
    initialize(tmp_path / "input", "demo")
    path = tmp_path / "input/study.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg.pop("sampling")
    cfg["generation"] = dict(
        blocks=dict(argon1=[1], argon2=[1]),
        operations=["translate", "compress", "coordinate"],
        attempts=32,
        keep=6,
    )
    cfg["plugins"] = {s: dict(name="demo") for s in plugins.STAGES}
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    result = run(path, out)
    assert result["method"] == "reference"
    hist = read(out / "report.json")["history"]
    assert hist[0]["acquired"][0]["score"] >= 10
    assert hist[0]["generation"]["selected"][0]["score"] >= 10
    passport = verify(out / "model")
    assert passport["winner"]["plugin_score"] == passport["winner"]["bytes"]
    assert set(passport["plugins"]) == set(plugins.STAGES)
    monkeypatch.setattr(plugins, "_entries", lambda stage: [])
    assert audit(out)["winner"] == passport["winner"]
    f = out / "model/passport.json"
    f.rename(out / "other")
    f.symlink_to(out / "other")
    with pytest.raises(ValueError, match="Symlink"):
        verify(out / "model")


def test_accuracy_gate(tmp_path, monkeypatch):
    register(monkeypatch, score)
    initialize(tmp_path / "input", "demo")
    path = tmp_path / "input/study.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["accuracy"]["force_meV_A"] = 1e-9
    cfg["plugins"] = {"model": dict(name="demo")}
    path.write_text(yaml.safe_dump(cfg))
    assert run(path, tmp_path / "run")["status"] == "NO_MATCH"
    assert not (tmp_path / "run/model").exists()


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), "0", None])
def test_invalid(monkeypatch, bad):
    register(monkeypatch, lambda c: bad)
    with pytest.raises(ValueError, match="finite"):
        plugins.resolve(dict(plugins=dict(model=dict(name="demo"))), "model")("id", {})


def test_registry(monkeypatch):
    cfg = dict(plugins=dict(model=dict(name="demo", options=dict(a=[1]))))

    def readonly(c):
        c.options["a"][0] = 5

    ep = register(monkeypatch, readonly)
    with pytest.raises(ValueError, match="failed"):
        plugins.resolve(cfg, "model")("id", {})
    ep.load = lambda: pytest.fail("discovery imported plugin")
    assert plugins.discover()["model"][0]["name"] == "demo"
    for entries in ([], [ep, ep]):
        monkeypatch.setattr(plugins, "_entries", lambda stage, entries=entries: entries)
        with pytest.raises(ValueError, match="Expected one"):
            plugins.validate(cfg)


def test_restart_checks_plugin(tmp_path, monkeypatch):
    from compact_mlff.study.methods import Ledger

    ep = register(monkeypatch, score)
    initialize(tmp_path / "input", "demo")
    path = tmp_path / "input/study.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["plugins"] = {"acquisition": dict(name="demo")}
    path.write_text(yaml.safe_dump(cfg))

    def interrupted(*args):
        raise RuntimeError("interruption")

    with monkeypatch.context() as m:
        m.setattr(Ledger, "get", interrupted)
        with pytest.raises(RuntimeError, match="interruption"):
            run(path, tmp_path / "run")
    ep.dist.version = "2"
    with pytest.raises(ValueError, match="Immutable"):
        run(path, tmp_path / "run", resume=True)


def test_fixed_benchmark_refuses_plugins(tmp_path, monkeypatch):
    from compact_mlff.study.evidence import benchmark

    register(monkeypatch, score)
    initialize(tmp_path / "input", "demo")
    path = tmp_path / "input/study.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["plugins"] = {"acquisition": dict(name="demo")}
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="fixed policies"):
        benchmark(path, tmp_path / "run", [1, 2])
