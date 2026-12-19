"""Evidence, export and checks for a matched revision experiment."""

from pathlib import Path

import numpy as np

from compact_mlff.data.split import sha256
from compact_mlff.study.control import coverage
from compact_mlff.study.storage import inventory, read, verify, write

from .audit import check_export, check_round, roles_for_seed
from .revision import fit_variant


def summarize(rows):
    result = {}
    for name in sorted({r["strategy"] for r in rows}):
        trials = [r for r in rows if r["strategy"] == name]
        last = [r["steps"][-1] for r in trials]
        values = [s["errors"]["B"] for s in last]
        result[name] = dict(
            mean_worst_force_meV_A=float(np.mean(values)),
            sd_meV_A=float(np.std(values, ddof=1)) if len(values) > 1 else None,
            mean_calls=float(np.mean([s["calls"] for s in last])),
            mean_cost=float(np.mean([s["cost"] for s in last])),
            false_negatives=sum(r["reliability"]["false_negatives"] for r in trials),
            failures=sum(r["reliability"]["failures"] for r in trials),
        )
    return result


def freeze(out, contract, rows, split, truth):
    """Lock the first predeclared seed and intervention arm. Never optimize across arms."""
    seed = contract["seeds"][0]
    row = next(r for r in rows if r["seed"] == seed and r["strategy"] == "intervention")
    cfg = contract["policy"]
    initial, pool, _, valid = split
    table = {f.id: f for f in initial + pool}
    trial = read(
        out / str(seed) / "intervention" / str(row["steps"][-1]["round"]) / "comparison.json"
    )["experiment"]
    floor = cfg.get("convergence", {}).get("coverage", 0)
    options = {}
    for key, variant in trial["variants"].items():
        train = [table[k] for k in variant["train_ids"]]
        rates = coverage(train, valid, cfg["radius"])
        if variant["deployable"] and min(rates.values()) >= floor:
            options[key] = (variant, rates)
    if (
        not options
        or row["diagnosis"]["action"] == "review_reference"
        or any(s["action"] == "review_reference" for s in row["steps"])
    ):
        return None
    metric = "latency_ms" if trial["objective"] == "latency" else "bytes"
    key = min(options, key=lambda k: (options[k][0][metric], len(options[k][0]["train_ids"]), k))
    v, rates = options[key]
    train = [table[k] for k in v["train_ids"]]
    _, payload = fit_variant(
        train, {f.id: truth[f.id] for f in train}, cfg, seed=seed, challenger=key in ("C", "D")
    )
    folder = out / "model"
    write(folder / "potential.json", payload)
    digest = sha256(folder / "potential.json")
    if digest != v["model_sha256"]:
        raise ValueError("Export does not reproduce selected model")
    winner = dict(
        name=key,
        seed=seed,
        strategy="intervention",
        sha256=digest,
        bytes=v["bytes"],
        train_ids=v["train_ids"],
        coverage=rates,
    )
    write(
        folder / "passport.json",
        dict(
            scope="development",
            contract=sha256(out / "protocol.json"),
            domain=contract["inputs"]["domain"],
            accuracy=cfg["accuracy"],
            reference=cfg["methods"],
            winner=winner,
            model=dict(file="potential.json", sha256=digest, bytes=v["bytes"], family=v["family"]),
            units=["eV", "eV/angstrom"],
            application_validated=False,
        ),
    )
    write(folder / "CONTENTS.json", inventory(folder))
    verify(folder)
    return winner


def finish(out, contract, rows, split, truth):
    winner = freeze(out, contract, rows, split, truth)
    summary = summarize(rows)
    matched = all(
        len({(r["steps"][-1]["cost"], r["steps"][-1]["calls"]) for r in rows if r["seed"] == seed})
        == 1
        for seed in contract["seeds"]
    )
    status = "DEVELOPMENT_MATCH" if winner else "NO_MATCH"
    write(
        out / "revision.json",
        dict(
            status=status,
            scope="development",
            summary=summary,
            matched_costs=matched,
            rows=rows,
            winner=winner,
            protocol=sha256(out / "protocol.json"),
            application_validated=False,
        ),
    )
    from compact_mlff.study.report import table

    content = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Revision study</title>',
        "<style>body{font:16px/1.5 system-ui;margin:4% auto;width:92%;color:#153345}table{border-collapse:collapse;width:100%}td,th{padding:.5em;text-align:left;border-bottom:1px solid #ddd}th{background:#134e52;color:white}tr:nth-child(even){background:#edf6f6}div{overflow:auto}</style>",
        "<h1>Dataset and model revision</h1>",
        f"<p>{status} · {len(contract['seeds'])} seed(s) · matched calls and costs per seed: {matched}</p>",
        "<p>Stored development replay. No new reference calls. Only the first seed and intervention arm can export a model. Confirm independently before scientific use.</p>",
        "<h2>Final pair model by acquisition policy</h2><p>Mean worst-system force RMSE across seeds. Miss counts include repeated evaluations of the same validation groups.</p>",
        table(
            ["Policy", "Mean meV/Å", "Mean calls", "Mean cost", "Missed failures", "Failures"],
            [
                [
                    k,
                    round(s["mean_worst_force_meV_A"], 3),
                    s["mean_calls"],
                    round(s["mean_cost"], 3),
                    s["false_negatives"],
                    s["failures"],
                ]
                for k, s in summary.items()
            ],
        ),
        "<h2>Crossed comparisons</h2><p>A and B use the pair model before and after acquisition. C and D use the angular challenger on the same sets. Each error is the worst system in meV/Å.</p>",
        table(
            [
                "Seed",
                "Policy",
                "Round",
                "Cost",
                "A",
                "B",
                "C",
                "D",
                "Acquired data diagnosis",
                "Development choice",
            ],
            [
                [
                    r["seed"],
                    r["strategy"],
                    s["round"],
                    round(s["cost"], 3),
                    *[round(s["errors"][k], 3) for k in "ABCD"],
                    s["action"],
                    s["recommendation"],
                ]
                for r in rows
                for s in r["steps"]
            ],
        ),
        "<h2>Reliability on development groups</h2><p>Missing values indicate insufficient evidence. Calibrated counts indicate fitted risk estimates. Empirical group coverage refers to the final pair model only.</p>",
        table(
            [
                "Seed",
                "Policy",
                "Groups",
                "Calibrated frames",
                "Recall",
                "Precision",
                "Bound coverage",
                "Next check",
            ],
            [
                [
                    r["seed"],
                    r["strategy"],
                    r["dev_groups"],
                    *[
                        r["reliability"][k]
                        for k in ("calibrated_frames", "recall", "precision", "coverage")
                    ],
                    r["diagnosis"]["advice"],
                ]
                for r in rows
            ],
        ),
        '<p><a href="revision.json">Full evidence index</a> · <a href="protocol.json">Protocol</a></p></html>',
    ]
    (out / "report.html").write_text("\n".join(content), encoding="utf-8")


def verify_revision(out):
    out = Path(out)
    if read(out / "CONTENTS.json") != inventory(out):
        raise ValueError("Revision evidence changed")
    result = read(out / "revision.json")
    protocol = read(out / "protocol.json", result["protocol"])
    rows = result["rows"]
    expected = {(seed, name) for seed in protocol["seeds"] for name in protocol["strategies"]}
    if (
        len(rows) != len(expected)
        or {(r["seed"], r["strategy"]) for r in rows} != expected
        or result["summary"] != summarize(rows)
        or result["application_validated"] is not False
    ):
        raise ValueError("Invalid revision summary")
    roles = {seed: roles_for_seed(out, seed, protocol) for seed in protocol["seeds"]}
    initial = {}
    for r in rows:
        previous = None
        for i, s in enumerate(r["steps"]):
            folder = out / str(r["seed"]) / r["strategy"] / str(i)
            outcome = read(folder / "outcome.json")
            locked = read(folder / "selection.json", outcome["selection"])
            if previous is None:
                previous = initial.setdefault(r["seed"], locked["train"])
            picks = s["picked"]
            selected = {a["id"] for a in locked["ranking"] if a["selected"]}
            if (
                locked["train"] != previous
                or locked["picked"] != picks
                or set(picks) != selected
                or len(picks) != len(selected)
                or selected.intersection(previous)
                or [p["id"] for p in outcome["observations"]] != picks
                or s["calls"] != locked["calls"]
                or s["cost"] != locked["cost"]
                or s["calls"] > protocol["policy"]["budget"]["max_calls"]
                or s["cost"]
                > protocol["policy"].get("convergence", {}).get("max_cost", np.inf) + 1e-10
            ):
                raise ValueError("Invalid replay history")
            previous = previous + picks
            comparison = read(folder / "comparison.json")
            check_round(protocol, roles[r["seed"]], r, i, locked, outcome, comparison)
            variants = comparison["experiment"]["variants"]
            for k, v in variants.items():
                if (
                    v["train_ids"] != (previous if k in "BD" else locked["train"])
                    or s["errors"][k] != v["worst_force_meV_A"]
                ):
                    raise ValueError("Unmatched crossed experiment")
    winner = result["winner"]
    if winner:
        passport = verify(out / "model")
        check_export(out, protocol, rows, winner, passport)
        if (
            passport["winner"] != winner
            or passport["contract"] != result["protocol"]
            or winner["seed"] != protocol["seeds"][0]
            or winner["strategy"] != "intervention"
            or passport["domain"] != protocol["inputs"]["domain"]
            or result["status"] != "DEVELOPMENT_MATCH"
        ):
            raise ValueError("Invalid revision export")
    elif (out / "model").exists() or result["status"] != "NO_MATCH":
        raise ValueError("Unexpected revision export")
    return dict(
        verified=True,
        status=result["status"],
        winner=winner,
        scope="development",
        matched_costs=result["matched_costs"],
        summary=result["summary"],
        report=str(out / "report.html"),
    )
