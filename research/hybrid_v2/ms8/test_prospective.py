from collections import Counter

import numpy as np
import pytest
from ase import Atoms

from . import evaluate, plan, refit


def test_roles():
    a = Atoms("MgCl2", positions=np.eye(3), cell=[9] * 3, pbc=True)
    row = plan.record(a, "frame", "evaluation", 9301, 12500, "original", 0)
    b = plan.atoms(row)
    assert b == a and b.info["site"] == 0
    with pytest.raises(ValueError, match="evaluation"):
        refit.additions("mgcl2", [b])


def test_nacl_schedule():
    a = Atoms(
        "Na2Cl2",
        positions=[[0, 0, 0], [4, 0, 0], [0, 4, 0], [4, 4, 0]],
        cell=[14] * 3,
        pbc=True,
    )
    counts = Counter()
    for seed in plan.SEEDS["nacl"]:
        for i in range(2):
            b, _, key = plan.challenge(a, seed, i)
            counts[key] += 1
            moved = np.flatnonzero(
                np.linalg.norm(a.positions - b.positions, axis=1) > 0
            )
            assert b.get_distance(*moved, mic=True) == pytest.approx(
                float(key.split("-")[-1])
            )
    assert counts == {"17-17-2.6": 2, "11-17-2.075": 2, "11-11-2.0": 2}


def test_outer():
    a = Atoms(
        "MgCl2", positions=[[4, 4, 4], [4, 4, 6], [4, 6, 4]], cell=[10] * 3, pbc=True
    ).repeat((2, 2, 2))
    b, site, _ = plan.challenge(a, 9301, 0)
    inner = a.get_all_distances(mic=True)[site] <= 4
    np.testing.assert_array_equal(a.positions[inner], b.positions[inner])
    assert np.any(a.positions[~inner] != b.positions[~inner])


def test_endpoints():
    d = np.zeros((4, 10))
    d[:, 1] = [0.1, 0.4, 0.2, 0.6]
    d[3, 4] = 0.3
    assert evaluate.score("nacl", d, None)["endpoint"] == pytest.approx(0.6)
    assert evaluate.score("mgcl2", d, np.array([0, 1]))["endpoint"] == pytest.approx(
        0.3
    )


def test_decision():
    def result(v):
        return {
            "endpoint": v,
            "ordinary": {"rmse": 0.05, "p95": 0.2},
            "engineering": True,
            "starts": {i: {"endpoint": v} for i in range(3)},
        }

    arms = {"baseline": result(0.4), "ordinary": result(0.3), "targeted": result(0.2)}
    costs = {
        "ordinary": {"clean": False, "seconds": 500},
        "targeted": {"clean": True, "seconds": 1800},
    }
    verdict = evaluate.decide(arms, costs)
    assert verdict["pilot_pass"]
    assert verdict["gain_per_gpu_hour"] == {"ordinary": None, "targeted": 0.4}
    t = arms["targeted"]
    t["ordinary"]["p95"] = 0.211
    assert not evaluate.decide(arms, costs)["pilot_pass"]
    t["ordinary"]["p95"] = 0.2
    for i in range(2):
        t["starts"][i]["endpoint"] = 0.3
    assert not evaluate.decide(arms, costs)["pilot_pass"]


def test_collector(tmp_path):
    from compact_mlff.study.storage import sha256, write

    from . import collect

    cost = {}
    for arm in ("ordinary", "targeted", "evaluation"):
        path = tmp_path / "datasets" / "nacl" / f"{arm}.extxyz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(arm)
        cost[arm] = {
            "receipts": [{}] * (12 if arm == "evaluation" else 8),
            "sha256": sha256(path),
            "seconds": 1800,
            "clean": arm != "ordinary",
        }
    probe = {"evaluation": cost.pop("evaluation")}
    folder = tmp_path / "fits" / "nacl"
    files = {}
    results = {}
    for family in ("automated", "previous"):
        models = {}
        for arm in ("baseline", "ordinary", "targeted"):
            key = f"{family}-{arm}.json"
            write(
                folder / key,
                {"count": 256 if arm == "baseline" else 264, "min_separation": 0.25},
            )
            files[key] = sha256(folder / key)
            model = evaluate.score("nacl", np.zeros((4, 13)), None)
            model["starts"] = {str(i): {"endpoint": 0} for i in range(3)}
            models[arm] = model
        results[family] = {"models": models, "decision": evaluate.decide(models, cost)}
    plan_path = tmp_path / "nacl-training.json"
    write(plan_path, {})
    write(folder / "protocol.json", {"inputs": sha256(plan_path)})
    write(
        folder / "freeze.json",
        {
            "protocol": sha256(folder / "protocol.json"),
            "files": files,
            "training_cost": cost,
        },
    )
    write(
        tmp_path / "nacl-results.json",
        {
            "freeze": sha256(folder / "freeze.json"),
            "cost": cost,
            "evaluation": probe,
            "results": results,
        },
    )
    report = collect.verify(tmp_path, "nacl")
    text = "\n".join(collect.section("nacl", report))
    assert "Primary comparison failed" in text and "timing ineligible" in text
    path.write_text("changed")
    with pytest.raises(ValueError, match="Changed labels"):
        collect.verify(tmp_path, "nacl")
