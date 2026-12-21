"""Verify archived paths and compare acquisition quality under matched budgets."""

import sys
from pathlib import Path

import numpy as np
from ase.io import read as load_xyz

from compact_mlff.study.storage import read, sha256, write

from .auto_physics import ROOT
from .auto_search import source


def aggregate(folder):
    acquire = folder / "acquire"
    guard = folder / "guard-v2"
    complete = read(acquire / "complete.json")
    plan = read(acquire / "plan.json", complete["plan"])
    if plan["source"] != source() or plan["inputs"] != sha256(folder / "ready.json"):
        raise ValueError("Acquisition sources changed")
    files = complete["files"]
    guarded = read(guard / "complete.json")
    if set(files) != {f"{i}-{s}.json" for i in range(3) for s in (71, 82, 93)} or set(
        files
    ) != set(guarded):
        raise ValueError("Incomplete replay")
    if read(guard / "plan.json")["input"] != sha256(acquire / "complete.json"):
        raise ValueError("Stale refit")
    results = []
    for key, h in sorted(files.items()):
        replay = read(acquire / key, h)
        updates = read(guard / key, guarded[key])
        for method, path in replay["results"].items():
            if (
                path["full"]["units"][: len(replay["start"])] != replay["start"]
                or path["full"]["units"][: len(path["limited"]["units"])]
                != path["limited"]["units"]
            ):
                raise ValueError("Unmatched start")
            if min(r["min_contact"] for r in updates[method].values()) < 0.25 - 1e-5:
                raise ValueError("Contact constraint failed")
        results.append((replay["results"], updates))
    summary = {}
    for budget in ("full", "limited"):
        by_method = {}
        for method in results[0][0]:
            old = [i[method][budget] for i, _ in results]
            new = [r[method][str(i[method][budget]["labels"])] for i, r in results]
            baseline = [
                r["original_order"][str(i["original_order"][budget]["labels"])]
                for i, r in results
            ]

            def means(entries):
                return {
                    k: float(np.mean([e[k] for e in entries]))
                    for k in entries[0]
                    if k != "units"
                }

            by_method[method] = {
                "initial": means(old),
                "constrained": means(new),
                "attractive": sum(r["min_contact"] < 0 for r in old),
                "below_margin": sum(r["min_contact"] < 0.25 - 1e-5 for r in old),
                "min_after": min(r["min_contact"] for r in new),
                "wins": sum(
                    a["rmse"] < b["rmse"] for a, b in zip(new, baseline, strict=True)
                ),
            }
        summary[budget] = by_method
    return summary


def audit(name, include_md=True):
    folder = ROOT / name
    path = folder / "search"
    result = read(path / "complete.json")
    plan = read(path / "plan.json", result["plan"])
    if plan["source"] != source() or plan["inputs"] != sha256(folder / "ready.json"):
        raise ValueError("Stale plan")
    held = []
    trials = {}
    for key, digest in result["files"].items():
        row = read(path / key, digest)
        held.extend(row["held"])
        selected = row["trials"][row["selected"]]
        if not selected["feasible"] or selected["min_separation"] < 0.25 - 1e-5:
            raise ValueError("Infeasible fit")
        trials[key] = {
            "choice": selected,
            "held": row["held"],
            "feasible": sum(v["feasible"] for v in row["trials"]),
            "total": len(row["trials"]),
        }
    if sorted(held) != sorted(map(int, read(folder / "ready.json")["probes"])):
        raise ValueError("Invalid outer split")
    controls = read(folder / "controls-v2.json")
    for key in ("ordinary", "stress", "all"):
        for metric, value in result[key].items():
            np.testing.assert_allclose(
                value, controls["summary"]["selected"][key][metric], rtol=1e-8
            )
    candidates = read(folder / "candidates.json")
    xyz = folder / "candidates.extxyz"
    if (
        candidates["export"] != sha256(xyz)
        or candidates["model"] != result["files"]["full.json"]
    ):
        raise ValueError("Changed candidates")
    images = load_xyz(xyz, ":")
    if len(images) != 8 or any(
        a.calc is not None or a.info["role"] != "unlabeled_training_candidate"
        for a in images
    ):
        raise ValueError("Expected unlabeled candidates")
    if name == "mgcl2":
        for a, b in zip(images[::2], images[1::2], strict=True):
            site = a.info["site"]
            inner = a.get_distances(site, range(len(a)), mic=True) <= 4
            if a.info["group_id"] != b.info["group_id"] or not np.array_equal(
                a.positions[inner], b.positions[inner]
            ):
                raise ValueError("Broken response pair")
    report = {
        "selection": trials,
        "controls": controls,
        "acquisition": aggregate(folder),
        "candidate_sha256": sha256(xyz),
        "candidate_units": candidates["total_units"],
        "fit": result["files"]["full.json"],
    }
    if include_md:
        if read(folder / "screen/plan.json")["model"] != report["fit"]:
            raise ValueError("Changed screening model")
        report["dynamics"] = {
            k: read(folder / "screen" / f"{k}.json") for k in ("selected", "previous")
        }
    return report


if __name__ == "__main__":
    data = {s: audit(s, "--static" not in sys.argv) for s in ("nacl", "mgcl2")}
    out = "static.json" if "--static" in sys.argv else "results.json"
    write(ROOT / out, {"source": sha256(Path(__file__)), **data})
    for name, r in data.items():
        for budget, methods in r["acquisition"].items():
            for k, m in methods.items():
                print(
                    name,
                    budget,
                    k,
                    m["attractive"],
                    m["wins"],
                    *[
                        round(m["constrained"].get(j, 0), 5)
                        for j in ("rmse", "max", "p95", "response")
                    ],
                )
