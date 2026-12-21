"""Freeze all six fits per salt before opening any of its evaluation labels."""

import sys
import time

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write as save
from audit_qe import audit

from compact_mlff.study.storage import read, sha256, write

from ..auto_ewald import corrected
from ..auto_search import report
from ..robustness import metrics
from . import plan, refit
from .sample import BASE, SEEDS


def wait_for(p):
    while not p.is_file():
        time.sleep(60)


def receive(name, stage):
    path = BASE / f"{name}-{stage}.json"
    wait_for(BASE / "frozen" / path.name)
    meta = read(path, read(BASE / "frozen" / path.name)["digest"])
    if meta["code"] != sha256(plan.__file__):
        raise ValueError("Changed plan")
    arms = {}
    records = {}
    for row in meta["rows"]:
        key = row["id"]
        folder = BASE / "qe" / key
        done = BASE / "done" / f"{key}.json"
        wait_for(done)
        receipt = read(done)
        result = read(folder / "result.json", receipt["result"])
        identity = read(folder / "identity.json", receipt["identity"])
        if identity != {"row": row, "recipe": sha256(BASE / f"{name}-qe.json")}:
            raise ValueError("Wrong geometry or reference")
        if any(sha256(folder / k) != h for k, h in result["files"].items()) or audit(
            folder
        ) != read(folder / "audit.json", receipt["audit"]):
            raise ValueError("Changed QE audit")
        if (stage == "evaluation") != (row["arm"] == "evaluation") or (
            row["seed"] in SEEDS[name]
        ) != (stage == "evaluation"):
            raise ValueError("Crossed training and evaluation")
        a = plan.atoms(row)
        a.calc = SinglePointCalculator(
            a, energy=result["energy"], forces=np.array(result["forces"])
        )
        arm = row["arm"]
        arms.setdefault(arm, []).append(a)
        records.setdefault(arm, []).append(receipt)
    totals = {}
    for arm, frames in arms.items():
        if len(frames) != (12 if stage == "evaluation" else 8):
            raise ValueError("Unexpected budget")
        dest = BASE / "datasets" / name / f"{arm}.extxyz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        save(tmp, frames, format="extxyz")
        if dest.exists() and sha256(tmp) != sha256(dest):
            raise ValueError("Changed export")
        tmp.replace(dest)
        totals[arm] = {
            "sha256": sha256(dest),
            "receipts": records[arm],
            "seconds": sum(r["seconds"] for r in records[arm]),
            "clean": all(r["attempts"] == 1 for r in records[arm]),
        }
    write(BASE / "datasets" / name / f"{stage}.json", totals)
    return arms, totals


def score(name, d, sites):
    raw = report(d, sites if name == "mgcl2" else None)
    ordinary = metrics(d[::2])
    stress = metrics(d[1::2])
    return {
        "ordinary": ordinary,
        "stress": stress,
        "all": raw,
        "endpoint": stress["max"] if name == "nacl" else raw["response"],
        "engineering": raw["energy_meV_atom"] <= 5
        and raw["rmse"] <= 0.1
        and raw["p95"] <= 0.35
        and raw["max"] <= 0.8,
    }


def assess(name, frames, fit):
    rows = []
    for a in frames:
        e, f = corrected(name, fit, a)
        rows.append(np.r_[e - a.get_potential_energy(), (f - a.get_forces()).ravel()])
    d = np.stack(rows)
    sites = np.array([a.info.get("site", -1) for a in frames[::2]])
    groups = np.array([a.info["group_id"] for a in frames])
    if not np.array_equal(groups[::2], groups[1::2]) or set(groups) != set(SEEDS[name]):
        raise ValueError("Incomplete evaluation pairs")
    if name == "mgcl2" and any(
        site < 0 or a.numbers[site] != 12
        for site, a in zip(sites, frames[::2], strict=True)
    ):
        raise ValueError("Invalid response centers")
    by_seed = {
        str(s): score(name, d[groups == s], sites[groups[::2] == s])
        for s in SEEDS[name]
    }
    return {
        **score(name, d, sites),
        "starts": by_seed,
        "frame_errors": {
            a.info["config_id"]: metrics(row[None])
            for a, row in zip(frames, d, strict=True)
        },
    }


def decide(results, cost):
    base, ordinary, target = [results[k] for k in ("baseline", "ordinary", "targeted")]
    wins = sum(
        r["endpoint"] < ordinary["starts"][k]["endpoint"]
        for k, r in target["starts"].items()
    )
    stable = all(
        target["ordinary"][k] <= 1.05 * base["ordinary"][k] for k in ("rmse", "p95")
    )
    gains = {
        k: (base["endpoint"] - results[k]["endpoint"]) * 3600 / cost[k]["seconds"]
        if cost[k]["clean"]
        else None
        for k in ("ordinary", "targeted")
    }
    return {
        "wins": wins,
        "routine_stable": stable,
        "gain_per_gpu_hour": gains,
        "pilot_pass": wins >= 2
        and stable
        and target["engineering"]
        and target["endpoint"] < min(base["endpoint"], ordinary["endpoint"]),
    }


def run(name):
    dest = BASE / "fits" / name
    write(
        dest / "protocol.json",
        {
            "refit": sha256(refit.__file__),
            "analysis": sha256(__file__),
            "protocol": sha256(refit.HERE / "MS8_PROSPECTIVE.md"),
            "inputs": sha256(BASE / f"{name}-training.json"),
        },
    )
    lock = dest / "freeze.json"
    if not lock.exists():
        data = refit.base(name)
        additions, cost = receive(name, "training")
        refit.refit(name, data, additions, dest)
        files = {
            f"{family}-{arm}.json": sha256(dest / f"{family}-{arm}.json")
            for family in ("automated", "previous")
            for arm in ("baseline", "ordinary", "targeted")
        }
        write(
            lock,
            {
                "files": files,
                "training_cost": cost,
                "protocol": sha256(dest / "protocol.json"),
            },
        )
    frozen = read(lock)
    if frozen["protocol"] != sha256(dest / "protocol.json"):
        raise ValueError("Changed protocol")
    models = {k: read(dest / k, h)["fit"] for k, h in frozen["files"].items()}
    evaluation, probe_cost = receive(name, "evaluation")
    results = {}
    for family in ("automated", "previous"):
        runs = {
            arm: assess(name, evaluation["evaluation"], models[f"{family}-{arm}.json"])
            for arm in ("baseline", "ordinary", "targeted")
        }
        results[family] = {
            "models": runs,
            "decision": decide(runs, frozen["training_cost"]),
        }
    write(
        BASE / f"{name}-results.json",
        {
            "freeze": sha256(lock),
            "cost": frozen["training_cost"],
            "evaluation": probe_cost,
            "results": results,
        },
    )
    print(name, results["automated"]["decision"], flush=True)


if __name__ == "__main__":
    run(("nacl", "mgcl2")[int(sys.argv[1])])
