"""Exercise solver policy and paired decisions without launching GPU calculations."""

from itertools import product

import pytest

from . import solvers as s
from .solver_inputs import CASES, EXTRA, OPTIONS, P2, P3, render, settings

RAW = (
    "&CONTROL\n calculation='scf'\n/\n&ELECTRONS\n conv_thr=1e-10\n/\nK_POINTS gamma\n"
)


def test_render():
    assert render(RAW, "control") == RAW
    for key in [*OPTIONS, *(a + "+" + b for a, b in product(P2, P3))]:
        result = render(RAW, key)
        assert "conv_thr=1e-10" in result
        for k, v in settings(key).items():
            assert f"{k} = {v!r}" in result
    for name in ("conv_thr", "tf+history12", "rmm+david4"):
        with pytest.raises(ValueError):
            render(RAW, name)
    with pytest.raises(ValueError):
        render(RAW.replace("1e-10", "1e-6"), "tf")


def test_pair_decisions():
    ref = {
        "elapsed": 100.0,
        "iterations": 14,
        "energy": -42.0,
        "forces": [[0.0, 0.0, 0.0]],
        "historical": {"pass": True},
        "attempts": 1,
        "timers": {},
        "scratch_bytes": 100,
        "wfc_bytes": 90,
        "memory": 100,
    }
    for changes, eligible in [
        ({"elapsed": 90.0}, True),
        ({"elapsed": 99.0}, False),
        ({"elapsed": 80.0, "attempts": 2}, False),
        ({"elapsed": 70.0, "energy": -41.0}, False),
    ]:
        row = s.pair("case", 0, "tf", {**ref, **changes}, ref)
        assert s.summarize([row] * 4, 4)["eligible"] == eligible
        assert not s.summarize([row] * 3, 4)["eligible"]
    assert not s.summarize([s.pair("case", 0, "tf", None, ref)], 1)["eligible"]


def test_mock_campaign(monkeypatch, tmp_path):
    def fake(data, phase, key, rep, arm):
        seconds = {"history12": 80.0, "rmm": 85.0, "history12+rmm": 75.0}.get(
            arm, 100.0
        )
        return {
            "elapsed": seconds,
            "iterations": 14,
            "energy": -42.0,
            "forces": [[0.0, 0.0, 0.0]],
            "historical": {"pass": True},
            "attempts": 1,
            "timers": {},
            "scratch_bytes": 100,
            "wfc_bytes": 90,
            "memory": 99,
        }

    monkeypatch.setattr(s, "trial", fake)
    monkeypatch.setattr(s, "OUT", tmp_path)
    s.write(tmp_path / "plan.json", {})
    opts = {k: list(P2) + list(P3) for k in ("nacl", "mgcl2")}
    screen = s.phase({}, "screen", CASES, opts, 1)
    winners = {k: s.choose(v) for k, v in screen.items()}
    assert all(row == ["history12", "rmm", "history12+rmm"] for row in winners.values())
    assert {k.split("-")[1] for k in CASES}.isdisjoint(k.split("-")[1] for k in EXTRA)
    confirm = s.phase({}, "confirmation", EXTRA, winners, 3)
    assert all(
        v["eligible"] and v["accepted"] == 6
        for salt in confirm.values()
        for v in salt.values()
    )


def test_io(tmp_path):
    from .solver_run import scratch_sizes

    for name in ("minimal", "nowf"):
        result = render(RAW, "history12+rmm+" + name)
        assert "disk_io" in result.split("&ELECTRONS")[0]
        with pytest.raises(ValueError):
            render(result, name)
    with pytest.raises(ValueError):
        render(RAW, "minimal+nowf")
    (tmp_path / "wfc1.dat").write_bytes(b"123")
    (tmp_path / "data.xml").write_bytes(b"4")
    assert scratch_sizes(tmp_path) == {"scratch_bytes": 4, "wfc_bytes": 3}
    row = {
        "arm": "minimal",
        "control_s": 100,
        "elapsed_s": 101,
        "speedup": 100 / 101,
        "memory": 10,
        "control_scratch_bytes": 100,
        "scratch_bytes": 1,
        "wfc_bytes": 0,
    }
    row["pass"] = True
    stats = s.summarize([row], 1)
    assert stats["storage_eligible"] and not stats["eligible"]
    assert not s.summarize([row], 2)["storage_eligible"]
    assert not s.summarize([dict(row, elapsed_s=104)], 1)["storage_eligible"]


def test_combined_confirmation():
    summary = {k: {"eligible": False} for k in [*P2, *P3]}
    summary["rmm"] = {"eligible": True, "throughput": 1.2}
    summary["tf"] = {"eligible": True, "throughput": 1.15}
    summary["minimal"] = {"storage_eligible": True, "scratch_fraction_saved": 0.99}
    summary["nowf"] = {"storage_eligible": True, "scratch_fraction_saved": 0.89}
    assert s.choose(summary) == ["tf", "rmm", "minimal", "tf+rmm+minimal"]
    summary["minimal"]["storage_eligible"] = False
    assert s.choose(summary)[-1] == "tf+rmm+nowf"


def test_staged_selection():
    from .staged import finalist, shortlist

    stats = {k: {"eligible": False, "storage_eligible": False} for k in OPTIONS}
    assert shortlist(stats) == finalist(stats) == []
    stats["minimal"].update(
        storage_eligible=True, scratch_fraction_saved=0.99, throughput=1
    )
    assert shortlist(stats) == finalist(stats) == ["minimal"]
    for k, speed in [("david4", 1.3), ("rmm", 1.1), ("tf", 1.2)]:
        stats[k].update(eligible=True, throughput=speed)
    assert shortlist(stats) == ["tf", "david4", "david4+minimal"]
    stats["david4+minimal"] = {
        **stats["david4"],
        "storage_eligible": True,
        "throughput": 1.29,
    }
    assert finalist(stats) == ["david4+minimal"]
    stats["david4+minimal"]["throughput"] = 1.2
    assert finalist(stats) == ["david4"]
