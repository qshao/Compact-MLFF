"""Run matched stored-label studies, locking scores before each acquisition."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from ase.io import write as export

from compact_mlff import plugins
from compact_mlff.data.split import sha256
from compact_mlff.physics.base import content_hash
from compact_mlff.study import design, models
from compact_mlff.study.storage import inventory, read, write

from .protocol import partition, prepare
from .revision import crossed, diagnose, fit_variant, reference_audit
from .risk import RiskModel, reliability
from .selection import generate, select


def subset(frames, truth):
    return {f.id: truth[f.id] for f in frames}


def feedback(train, labels, cfg):
    """Use one preselected training probe per system for the adaptive baseline."""
    probes = [next(f for f in train if f.system == s) for s in cfg["systems"]]
    core = [f for f in train if f not in probes]
    calc, _ = fit_variant(core, labels, cfg, seed=cfg["seed"], challenger=False)
    errors = {}
    for f in probes:
        e, force = models.predict(calc, f.atoms)
        a = cfg["accuracy"]
        de = abs(e - labels[f.id]["energy"]) * 1000 / len(force)
        df = 1000 * (force - np.asarray(labels[f.id]["forces"]))
        errors[f.system] = max(
            de / a["energy_meV_atom"],
            float(np.sqrt(np.mean(df**2))) / a["force_meV_A"],
            float(abs(df).max()) / a["worst_meV_A"],
        )
    return core, dict(
        validation=[replace(f, role="valid") for f in probes],
        errors=errors,
        weights={s: r["weight"] for s, r in cfg["systems"].items()},
        radius=cfg["radius"],
    )


def disagreement(train, labels, remaining, cfg):
    species = sorted(set(train[0].atoms.numbers.tolist()))
    committee = [
        design.PairCalculator(design.fit(train, labels, species, cfg["cutoff"], n))
        for n in (6, 8, 12)
    ]
    return {
        f.id: float(
            np.sqrt(np.mean(np.var([models.predict(c, f.atoms)[1] for c in committee], axis=0)))
            * 1000
        )
        for f in remaining
    }


def observe(predictor, f, truth, pred):
    point = truth[f.id]
    record = predictor.observe(f, point, pred)
    record.update(reference_audit(point, tolerance_meV_A=predictor.limits["force_meV_A"]))
    return record


def predictor_for(train, truth, cfg, calibration):
    return RiskModel(
        train,
        subset(train, truth),
        cfg,
        calibration=calibration,
        calibration_labels=subset(calibration, truth),
    )


def intervention(prior, train, labels, cfg, seed, remaining, scores):
    """Use only previously acquired residuals to revise the next batch."""
    from scipy.spatial import cKDTree

    action = prior["action"]
    extra = {}
    if action == "collect_data":
        failed = {f["id"] for f in prior["findings"] if f["action"] == "collect_data"}
        centers = cKDTree(np.vstack([f.x for f in train if f.id in failed]))
        for f in remaining:
            distance = float(np.mean(centers.query(f.x)[0]))
            extra[f.id] = 1 + float(np.exp(-distance / cfg["radius"]))
    elif action == "test_challenger":
        challenger, _ = fit_variant(train, labels, cfg, seed=seed, challenger=True)
        for f in remaining:
            _, forces = models.predict(challenger, f.atoms)
            difference = float(
                1000 * np.sqrt(np.mean((forces - np.asarray(scores[f.id]["forces"])) ** 2))
            )
            extra[f.id] = 1 + min(1, difference / cfg["accuracy"]["force_meV_A"])
    elif action in ("review_reference", "recalibrate"):
        # Move toward information gain while the error scale is suspect.
        extra = {f.id: 1 / max(1e-6, scores[f.id]["risk"]) for f in remaining}

    def score(identifier, row):
        return row["default_score"] * extra.get(identifier, 1.0)

    return score, dict(action=action, multipliers=extra)


def lock_choice(
    folder, train, remaining, truth, contract, strategy, seed, step, calibration, valid, cache
):
    cfg = contract["policy"]
    costs = contract["costs"]
    fixed = train + valid + calibration
    debit = sum(costs[f.id] for f in fixed)
    budget = cfg["budget"]
    money = cfg.get("convergence", {}).get("max_cost", sum(costs.values())) - debit
    count = min(budget["batch"], budget["max_calls"] - len(fixed))
    if not remaining or count < 1 or money + 1e-10 < min(costs[f.id] for f in remaining):
        return None
    start = perf_counter()
    key = tuple(f.id for f in train)
    if key not in cache:
        model = predictor_for(train, truth, cfg, calibration)
        scores = {f.id: model.predict(f) for f in remaining}
        cache[key] = model, scores
    model, scores = cache[key]
    labels = subset(train, truth)
    context = {"radius": cfg["radius"]}
    known = train
    if strategy == "adaptive":
        known, context = feedback(train, labels, cfg)
    if strategy == "committee":
        spread = disagreement(train, labels, remaining, cfg)
        scores = {k: dict(v, committee=spread[k]) for k, v in scores.items()}
    plugin = plugins.resolve(cfg, "acquisition") if strategy == "plugin" else None
    adaptation = None
    if strategy == "intervention" and step:
        prior = read(folder.parent / str(step - 1) / "outcome.json")["diagnosis"]
        plugin, adaptation = intervention(prior, train, labels, cfg, seed, remaining, scores)
    picked, ranking = select(
        known,
        remaining,
        scores,
        costs,
        strategy="risk_diversity" if strategy == "plugin" else strategy,
        batch=count,
        budget=money,
        seed=seed + step,
        audit_slots=min(count, contract["audit_slots"]),
        scorer=plugin,
        adaptive_context=context,
    )
    if not picked:
        return None
    price = sum(costs[f.id] for f in picked)
    if (
        price > money + 1e-10
        or len(picked) > count
        or len(set(picked)) != len(picked)
        or any(f not in remaining for f in picked)
    ):
        raise ValueError("Unfunded or repeated selection")
    # Persist all scores and predictions before looking up any selected label.
    frozen = dict(
        train=list(labels),
        training_digest=content_hash(labels),
        strategy=strategy,
        seed=seed,
        step=step,
        model=model.summary,
        adaptation=adaptation,
        predictions=scores,
        ranking=ranking,
        picked=[f.id for f in picked],
        calls=len(fixed) + len(picked),
        cost=debit + price,
        remaining_calls=budget["max_calls"] - len(fixed) - len(picked),
        remaining_cost=money - price if "max_cost" in cfg.get("convergence", {}) else None,
    )
    write(folder / "selection.json", frozen)
    return picked, model, frozen, perf_counter() - start


def replay_arm(out, contract, seed, strategy, split, truth, cache):
    cfg = contract["policy"]
    initial, pool, calibration, valid = split
    train, remaining = list(initial), list(pool)
    steps = []
    for i in range(cfg["budget"]["rounds"]):
        folder = out / str(seed) / strategy / str(i)
        result = folder / "outcome.json"
        if not result.exists():
            choice = lock_choice(
                folder,
                train,
                remaining,
                truth,
                contract,
                strategy,
                seed,
                i,
                calibration,
                valid,
                cache,
            )
            if choice is None:
                break
            picked, model, frozen, seconds = choice
            audited = {r["id"] for r in frozen["ranking"] if r["selected"] and r.get("audit")}
            records = [
                dict(observe(model, f, truth, frozen["predictions"][f.id]), audit=f.id in audited)
                for f in picked
            ]
            diagnosis = diagnose(records, radius=cfg["radius"])
            write(
                result,
                dict(
                    selection=sha256(folder / "selection.json"),
                    observations=records,
                    diagnosis=diagnosis,
                    scoring_seconds=seconds,
                ),
            )
        outcome = read(result)
        frozen = read(folder / "selection.json", outcome["selection"])
        if frozen["train"] != [f.id for f in train] or frozen["training_digest"] != content_hash(
            subset(train, truth)
        ):
            raise ValueError("Training history changed")
        for frame_id in frozen["picked"]:
            f = next(f for f in remaining if f.id == frame_id)
            train.append(f)
            remaining.remove(f)
        steps.append(
            dict(
                round=i,
                action=outcome["diagnosis"]["action"],
                calls=frozen["calls"],
                cost=frozen["cost"],
                picked=frozen["picked"],
                scoring_seconds=outcome["scoring_seconds"],
            )
        )
    if not steps:
        raise ValueError("No selection under the supplied budget")
    return steps, train


def assess(out, contract, seed, strategy, split, steps, truth, cache):
    """Post-selection evaluation. No validation feedback can change an acquisition."""
    cfg = contract["policy"]
    initial, pool, calibration, valid = split
    previous = list(initial)
    indexed = {f.id: f for f in pool}
    audit = []
    for step in steps:
        folder = out / str(seed) / strategy / str(step["round"])
        added = [indexed[k] for k in step["picked"]]
        audit.extend(row for row in read(folder / "outcome.json")["observations"] if row["audit"])
        key = tuple(f.id for f in previous + added)
        if not (folder / "comparison.json").exists():
            if key not in cache:
                cache[key] = (predictor_for(previous + added, truth, cfg, calibration), {})
            model = cache[key][0]
            predictions = {f.id: model.predict(f) for f in valid}
            write(folder / "validation.json", predictions)
            records = [observe(model, f, truth, predictions[f.id]) for f in valid]
            start = perf_counter()
            comparison = crossed(
                previous, added, valid, subset(previous + added + valid, truth), cfg, seed=seed
            )
            write(
                folder / "comparison.json",
                dict(
                    experiment=comparison,
                    seconds=perf_counter() - start,
                    observations=records,
                    reliability=reliability(records),
                    diagnosis=diagnose(records, radius=cfg["radius"]),
                ),
            )
        result = read(folder / "comparison.json")
        trial = result["experiment"]
        step["comparison_seconds"] = result["seconds"]
        step["recommendation"] = trial["recommendation"]
        step["errors"] = {k: v["worst_force_meV_A"] for k, v in trial["variants"].items()}
        previous.extend(added)
    return dict(
        seed=seed,
        strategy=strategy,
        steps=steps,
        reliability=result["reliability"],
        audit=reliability(audit) if audit else None,
        diagnosis=result["diagnosis"],
        dev_groups=len({f.parent for f in valid}),
    )


def revise(
    config,
    out,
    *,
    seeds=(17, 41, 73),
    calibration_groups=0,
    audit_slots=0,
    attempts=0,
    keep=4,
    resume=False,
):
    import fcntl

    from .report import finish, verify_revision

    out = Path(out)
    contract, frames, truth = prepare(
        config, seeds, calibration_groups, audit_slots, attempts, keep
    )
    splits = {seed: partition(frames, contract, seed) for seed in seeds}
    if resume and (not (out / "protocol.json").is_file() or (out / "CONTENTS.json").exists()):
        raise ValueError("Resume requires an interrupted revision")
    out.mkdir(parents=True, exist_ok=resume)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(out / "protocol.json", contract)
        rows = []
        for seed, split in splits.items():
            write(
                out / str(seed) / "roles.json",
                {
                    role: [dict(id=f.id, group=f.parent, system=f.system) for f in frameset]
                    for role, frameset in zip(
                        ("anchors", "candidates", "calibration", "validation"), split, strict=True
                    )
                },
            )
            cache = {}
            arms = {
                name: replay_arm(out, contract, seed, name, split, truth, cache)
                for name in contract["strategies"]
            }
            for name, (steps, train) in arms.items():
                rows.append(assess(out, contract, seed, name, split, steps, truth, cache))
            if attempts:
                train = arms["intervention"][1]
                predictor = predictor_for(train, truth, contract["policy"], split[2])
                batch, record = generate(
                    train,
                    [f for f in frames if f not in train],
                    contract["policy"],
                    predictor,
                    seed=seed,
                    attempts=attempts,
                    keep=keep,
                )
                write(
                    out / str(seed) / "proposals.json",
                    dict(evidence=record, selected=len(batch), label_calls=0),
                )
                if batch:
                    export(
                        out / str(seed) / "proposals.extxyz",
                        [f.atoms for f in batch],
                        format="extxyz",
                    )
        if sha256(Path(config)) != contract["inputs"]["files"]["config"]:
            raise ValueError("Configuration changed during replay")
        finish(out, contract, rows, splits[seeds[0]], truth)
        write(out / "CONTENTS.json", inventory(out))
    return verify_revision(out)
