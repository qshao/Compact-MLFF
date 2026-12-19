"""Development-only diagnosis and paired data/model intervention experiments."""

import hashlib
import json
from collections import Counter
from time import perf_counter

import numpy as np

from compact_mlff.physics.base import content_hash
from compact_mlff.study import control, design, models, network, search
from compact_mlff.study.chemistry import vocabulary

# Diagnostic hypotheses. A broad disagreement is not by itself grounds to buy a label.
_ADVICE = {
    "collect_data": "Test a diverse batch near the poorly supported environments.",
    "review_reference": "Check provenance, units, atom order and convergence before requesting a paired recalculation.",
    "test_challenger": "Audit shared reference errors first, then compare the angular model on identical labels.",
    "recalibrate": "Check optimizer stability and uncertainty calibration on new source groups.",
    "audit": "Retain random audits and rare-event probes.",
    "inconclusive": "Collect independent development evidence before revising the model.",
}


def reference_audit(label, *, tolerance_meV_A):
    """Net-force check for a closed system without external fields. Never alter labels."""
    forces = np.asarray(label["forces"], float)
    if (
        forces.ndim != 2
        or forces.shape[1] != 3
        or not len(forces)
        or not np.isfinite(forces).all()
        or not np.isfinite(label["energy"])
        or not np.isfinite(tolerance_meV_A)
        or tolerance_meV_A <= 0
    ):
        raise ValueError("Invalid reference or audit tolerance")
    net = float(1000 * np.linalg.norm(forces.sum(axis=0)))
    return dict(
        net_force_meV_A=net,
        net_force_tolerance_meV_A=tolerance_meV_A,
        reference_issue=net > tolerance_meV_A,
    )


def diagnose(records, *, radius):
    """Rank follow-up experiments using observed development errors only.

    The rules are heuristic. Spread is in component units, so the comparison uses
    measured force RMSE. A reference flag requests review, never automatic deletion.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected positive support radius")
    records = list(records)
    for row in records:
        if row.get("role", "pool") not in ("pool", "valid", "calibration", "audit"):
            raise ValueError("Only development observations may be diagnosed")
        vals = [row[k] for k in ("spread", "novelty", "ratio", "force_meV_A", "risk")]
        if not np.isfinite(vals).all() or min(vals) < 0 or row["risk"] > 1:
            raise ValueError("Invalid development observation")
    findings = []
    for row in records:
        peers = [
            other
            for other in records
            if other["system"] == row["system"]
            and other["group"] != row["group"]
            and other["novelty"] <= radius
        ]
        isolated = (
            row["novelty"] <= radius
            and row["ratio"] >= 3
            and len({p["group"] for p in peers}) >= 2
            and all(not p["failed"] for p in peers)
        )
        transfer = row.get("transfer_failed") or row.get("transfer_risk")
        if row.get("reference_issue") or transfer or isolated:
            action = "review_reference"
            reason = (
                "transfer_check"
                if transfer
                else ("reference_flag" if row.get("reference_issue") else "isolated_residual")
            )
        elif row["failed"] and row["novelty"] > radius:
            action, reason = "collect_data", "uncovered_failure"
        elif row["failed"] and (
            (row["spread"] > 0 or row["calibrated"])
            and row["spread"] <= 0.5 * row["force_meV_A"]
            or (row["calibrated"] and row["risk"] < 0.2)
        ):
            action, reason = "test_challenger", "covered_low_spread_or_missed_failure"
        elif row["failed"]:
            action, reason = "inconclusive", "covered_failure"
        elif (row["calibrated"] and row["risk"] >= 0.8) or row["spread"] > 2 * max(
            row["force_meV_A"], 1e-6
        ):
            action, reason = "recalibrate", "possible_overprediction"
        else:
            action, reason = "audit", "within_frame_limits"
        findings.append(
            dict(
                id=row["id"],
                group=row["group"],
                system=row["system"],
                action=action,
                reason=reason,
                ratio=row["ratio"],
                failed=bool(row["failed"]),
                calibrated=bool(row["calibrated"]),
                novelty=row["novelty"],
                spread=row["spread"],
                risk=row["risk"],
            )
        )
    counts = Counter(f["action"] for f in findings)
    # Reference integrity takes priority. Otherwise handle the largest failed gate first.
    if "review_reference" in counts:
        action = "review_reference"
    elif any(f["failed"] for f in findings):
        action = max((f for f in findings if f["failed"]), key=lambda f: (f["ratio"], f["id"]))[
            "action"
        ]
    elif not findings:
        action = "inconclusive"
    else:
        action = "recalibrate" if "recalibrate" in counts else "audit"
    return dict(
        action=action,
        advice=_ADVICE[action],
        counts=dict(counts),
        findings=findings,
        groups=len({r["group"] for r in records}),
        radius=radius,
        disable_correction=any(r.get("transfer_failed", False) for r in records),
        request_paired_audit=any(r.get("transfer_risk", False) for r in records),
        heuristic=True,
    )


def fit_variant(frames, labels, cfg, *, seed, challenger):
    """Fit the exact variant used by the crossed experiment on pool labels only."""
    if not frames or any(f.role != "pool" for f in frames):
        raise ValueError("Fit requires development pool frames only")
    selected = {f.id: labels[f.id] for f in frames}
    if challenger:
        architecture = dict(family="network", width=24, depth=2, radial=8, angular=True)
        payload = network.train(frames, selected, architecture, seed, cfg["cutoff"])
        return network.NetworkCalculator(payload), payload
    payload = design.fit(frames, selected, vocabulary(frames), cfg["cutoff"], 8)
    payload["family"] = "pair"
    return design.PairCalculator(payload), payload


def _assess(training, validation, labels, cfg, seed, challenger, limits):
    start = perf_counter()
    calc, payload = fit_variant(training, labels, cfg, seed=seed, challenger=challenger)
    fit_seconds = perf_counter() - start
    raw = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    test = {f.id: labels[f.id] for f in validation}
    assessment = models.evaluate(calc, validation, test, cfg["accuracy"])
    profile = search.profile(calc, validation, limits, len(raw))
    rejected = list(profile["rejected"])
    coverage = None
    floor = cfg.get("convergence", {}).get("coverage")
    if floor is not None:
        coverage = control.coverage(training, validation, cfg["radius"])
        if min(coverage.values()) < floor:
            rejected.append("coverage")
    if assessment["fd_error_eV_A"] > 0.005:
        rejected.append("derivative")
    # The digest binds model inputs but excludes the evaluation references.
    digest = content_hash(
        [
            dict(
                id=f.id,
                geometry=f.digest,
                energy=float(labels[f.id]["energy"]),
                forces=np.asarray(labels[f.id]["forces"], float).tolist(),
            )
            for f in training
        ]
    )
    return dict(
        **assessment,
        model_sha256=hashlib.sha256(raw).hexdigest(),
        training_sha256=digest,
        train_ids=[f.id for f in training],
        family=payload["family"],
        fit_seconds=fit_seconds,
        latency_ms=profile["ms"],
        bytes=len(raw),
        profile=profile,
        rejected=rejected,
        coverage=coverage,
        deployable=not rejected and assessment["passed"],
        worst_force_meV_A=max(v["force_meV_A"] for v in assessment["systems"].values()),
    )


def _contrasts(variants):
    """Positive differences are improvement, in meV/Å."""
    effects = {}
    regressions = {}
    for name, left, right in (
        ("data_pair", "A", "B"),
        ("data_angular", "C", "D"),
        ("model_initial", "A", "C"),
        ("model_expanded", "B", "D"),
        ("joint", "A", "D"),
    ):
        a, b = variants[left], variants[right]
        diff = {
            s: a["systems"][s]["force_meV_A"] - b["systems"][s]["force_meV_A"] for s in a["systems"]
        }
        effects[name] = dict(
            by_system=diff, worst_force_gain_meV_A=a["worst_force_meV_A"] - b["worst_force_meV_A"]
        )
        regressions[name] = [s for s, value in diff.items() if value < -1e-9]
    effects["interaction_meV_A"] = {
        s: effects["data_angular"]["by_system"][s] - gain
        for s, gain in effects["data_pair"]["by_system"].items()
    }
    return effects, regressions


def crossed(training, added, validation, labels, cfg, *, seed, limits=None):
    """Evaluate matched pair and angular models before and after a batch.

    Every variant sees the same validation groups, none of which are fitted.
    The recommendation concerns this development split only. No artifact is exported.
    """
    training, added, validation = map(list, (training, added, validation))
    expanded = training + added
    if (
        not training
        or not validation
        or any(f.role != "pool" for f in expanded)
        or any(f.role != "valid" for f in validation)
    ):
        raise ValueError("Expected nonempty development pool and validation sets")
    all_frames = expanded + validation
    if (
        len({f.id for f in all_frames}) != len(all_frames)
        or {f.parent for f in expanded} & {f.parent for f in validation}
        or {f.digest for f in expanded} & {f.digest for f in validation}
    ):
        raise ValueError("Overlapping development groups, geometry or frame IDs")
    if any(set(f.atoms.numbers) != set(training[0].atoms.numbers) for f in all_frames):
        raise ValueError("Crossed pair baseline requires the same element set")
    for f in all_frames:
        point = labels[f.id]
        force = np.asarray(point["forces"], float)
        if (
            force.shape != (len(f.atoms), 3)
            or not np.isfinite(force).all()
            or not np.isfinite(point["energy"])
        ):
            raise ValueError("Invalid development label")
    settings = dict(cfg.get("search", {}))
    settings.update(limits or {})
    settings.setdefault("objective", "bytes")
    variants = {}
    for key, frames in (("A", training), ("B", expanded), ("C", training), ("D", expanded)):
        if not added and key in ("B", "D"):
            variants[key] = dict(variants["A" if key == "B" else "C"], fit_seconds=0.0)
        else:
            variants[key] = _assess(
                frames, validation, labels, cfg, seed, key in ("C", "D"), settings
            )
    effects, regressions = _contrasts(variants)
    eligible = {k: v for k, v in variants.items() if v["deployable"]}
    winner = min(
        eligible,
        key=lambda k: (
            eligible[k]["latency_ms"]
            if settings["objective"] == "latency"
            else eligible[k]["bytes"],
            len(eligible[k]["train_ids"]),
            k,
        ),
        default=None,
    )
    recommendation = {
        "A": "keep_baseline",
        "B": "collect_data",
        "C": "test_challenger",
        "D": "revise_both",
        None: "inconclusive",
    }[winner]
    return dict(
        seed=seed,
        variants=variants,
        effects=effects,
        regressions=regressions,
        validation_ids=[f.id for f in validation],
        validation_groups=sorted({f.parent for f in validation}),
        objective=settings["objective"],
        winner=winner,
        recommendation=recommendation,
        application_validated=False,
    )
