"""P21, P23, P24 and P25. All model decisions use development pool groups."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from ..study.control import cost
from ..uncertainty.revision import reference_audit


def partition(frames, cfg, seed):
    valid = [f for f in frames if f.role == "valid"]
    pool = [f for f in frames if f.role == "pool"]
    groups = sorted({f.parent for f in pool})
    if len(groups) < 4 or not valid or set(groups) & {f.parent for f in valid}:
        raise ValueError(
            "Need four independent training groups and separate validation"
        )
    available = cfg["budget"]["max_calls"] - len(valid)
    unit = cost(cfg, pool[0], cfg["target"])
    if "max_cost" in cfg.get("convergence", {}):
        available = min(
            available, int(cfg["convergence"]["max_cost"] / unit) - len(valid)
        )
    available = min(
        available,
        anchor_count(cfg, groups) + cfg["budget"]["rounds"] * cfg["budget"]["batch"],
    )
    if available < len(groups):
        raise ValueError("Budget cannot cover each group")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    queues = [[f for f in pool if f.parent == g] for g in groups]
    for q in queues:
        rng.shuffle(q)
    chosen = []
    while len(chosen) < min(len(pool), available):
        for q in queues:
            if q and len(chosen) < available:
                chosen.append(q.pop())
    return chosen, valid


def folds(frames):
    for g in sorted({f.parent for f in frames}):
        yield (
            g,
            [f for f in frames if f.parent != g],
            [f for f in frames if f.parent == g],
        )


def metrics(rows, limits):
    scores = {}
    for name in sorted({r["system"] for r in rows}):
        sub = [r for r in rows if r["system"] == name]
        stats = {
            k: float(np.sqrt(np.mean([r[k] ** 2 for r in sub])))
            for k in ("force_meV_A", "energy_meV_atom")
        }
        stats["worst_meV_A"] = max(r["worst_meV_A"] for r in sub)
        stats["ratio"] = max(v / limits[k] for k, v in stats.items())
        scores[name] = stats
    return dict(systems=scores, ratio=max(r["ratio"] for r in scores.values()))


def rmse(rows):
    return float(np.sqrt(np.mean([r["force_meV_A"] ** 2 for r in rows])))


def paired(deltas, seed, margin):
    values = np.asarray(deltas)
    samples = (
        np.random.default_rng(seed).choice(values, size=(2000, len(values))).mean(1)
    )
    lo, hi = np.percentile(samples, [2.5, 97.5])
    verdict = "inconclusive"
    # Overlapping refits induce dependence. These are exploratory intervals only.
    if len(values) >= 8:
        if hi < -margin:
            verdict = "lower_error_signal"
        if lo > margin:
            verdict = "higher_error_signal"
    return dict(
        mean=float(values.mean()),
        group_deltas=deltas,
        bootstrap95=[float(lo), float(hi)],
        decision=verdict,
        margin=margin,
        groups=len(values),
    )


def rank(fits, frames, arms, limits):
    scores = {}
    for name, arm in arms.items():
        rows = []
        for _, train, test in folds(frames):
            spec = fits.fit(train, arm)
            rows.extend(fits.errors(test, spec, arm))
        scores[name] = dict(
            **metrics(rows, limits),
            parameters=len(spec["weights"]) + len(spec["charges"] or []),
            rows=rows,
        )

    def key(name):
        r = scores[name]
        return (
            (0, r["parameters"], r["ratio"])
            if r["ratio"] <= 1
            else (1, r["ratio"], r["parameters"])
        )

    return min(scores, key=key), scores


def nested(fits, pool, arms, limits, seed, margin):
    outer = []
    for g, train, test in folds(pool):
        name, scores = rank(fits, train, arms, limits)
        rows = fits.errors(test, fits.fit(train, arms[name]), arms[name])
        baseline = fits.errors(test, fits.fit(train, arms["base"]), arms["base"])
        outer.append(
            dict(
                group=g,
                train=sorted({f.parent for f in train}),
                winner=name,
                inner={k: r["ratio"] for k, r in scores.items()},
                rows=rows,
                baseline=baseline,
                delta=rmse(rows) - rmse(baseline),
            )
        )
    choice, scores = rank(fits, pool, arms, limits)
    return dict(
        choice=choice,
        scores=scores,
        outer=outer,
        paired=paired([o["delta"] for o in outer], seed, margin),
    )


def influence(fits, pool, arm, scores, limits, radius):
    by_id = {r["id"]: r for r in scores["rows"]}
    records = []
    effects = {}
    for g, others, held in folds(pool):
        # Compare removing this trajectory on identical other-group probes.
        differences = []
        for h, train, test in folds(others):
            compact = fits.errors(test, fits.fit(train, arm), arm)
            differences.append(rmse(compact) - rmse([by_id[f.id] for f in test]))
        effects[g] = float(np.mean(differences))
        tree = cKDTree(np.vstack([f.x for f in others]))
        for f in held:
            audit = reference_audit(
                {
                    "energy": f.atoms.get_potential_energy(),
                    "forces": f.atoms.get_forces(),
                },
                tolerance_meV_A=limits["force_meV_A"],
            )
            novelty = float(np.quantile(tree.query(f.x)[0], 0.95))
            err = by_id[f.id]["force_meV_A"]
            if audit["reference_issue"]:
                label = "review_reference"
            elif err > limits["force_meV_A"]:
                label = "coverage_gap" if novelty > radius else "shared_bias_candidate"
            elif novelty <= radius and effects[g] <= 0:
                label = "redundancy_candidate"
            else:
                label = "retain"
            records.append(
                dict(
                    id=f.id,
                    group=g,
                    novelty95=novelty,
                    error=err,
                    action=label,
                    **audit,
                )
            )
    return dict(records=records, removal_delta_meV_A=effects)


def extrapolate(points):
    """Bounded descriptive fit. Sparse or nondecreasing curves get no forecast."""
    if len(points) < 5:
        return dict(status="insufficient_group_counts")
    x, y = np.array([[p["mean_frames"], p["mean_error"]] for p in points]).T
    if y[0] <= y[-1] or (np.diff(y) > 0).sum() > 1 or min(y) <= 0:
        return dict(status="unstable_curve")
    fit = least_squares(
        lambda w: w[0] + w[1] * x ** (-w[2]) - y,
        [y[-1] / 2, y[0], 0.5],
        bounds=([0, 0, 0.01], [np.inf, np.inf, 3.0]),
    )
    a, b, c = fit.x
    if not fit.success or np.any(fit.active_mask) or np.linalg.cond(fit.jac) > 1e7:
        return dict(status="unidentified")
    return dict(
        status="exploratory",
        floor=float(a),
        beta=float(c),
        predicted_gain_one_frame=float(b * (x[-1] ** -c - (x[-1] + 1) ** -c)),
    )


def curves(fits, pool, arm, seeds, unit):
    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for g, train, test in folds(pool):
            names = sorted({f.parent for f in train})
            rng.shuffle(names)
            for n in range(1, len(names) + 1):
                subset = [f for f in train if f.parent in names[:n]]
                score = rmse(fits.errors(test, fits.fit(subset, arm), arm))
                results.append(
                    dict(seed=seed, test=g, groups=n, frames=len(subset), error=score)
                )
    points = []
    for n in sorted({r["groups"] for r in results}):
        subset = [r for r in results if r["groups"] == n]
        x = float(np.mean([r["frames"] for r in subset]))
        y = [r["error"] for r in subset]
        p = dict(
            groups=n,
            mean_frames=x,
            mean_cost=x * unit,
            mean_error=float(np.mean(y)),
            range=[min(y), max(y)],
        )
        if points:
            old = points[-1]
            p["gain_per_cost"] = (old["mean_error"] - p["mean_error"]) / (
                p["mean_cost"] - old["mean_cost"]
            )
        points.append(p)
    return dict(trials=results, points=points, forecast=extrapolate(points))


def diagnose(cv, quality, curve):
    flags = {r["action"] for r in quality["records"]}
    scores = cv["scores"]
    actions = []
    if "review_reference" in flags:
        actions.append("audit_reference_before_refit")
    if "coverage_gap" in flags and curve["points"][-1]["gain_per_cost"] > 0:
        actions.append("review_unlabeled_proposals")
    if "shared_bias_candidate" in flags or scores[cv["choice"]]["ratio"] > 1:
        actions.append("compare_richer_architecture")
    if "redundancy_candidate" in flags:
        actions.append("test_group_pruning_before_removal")
    if cv["paired"]["decision"] == "inconclusive":
        actions.append("obtain_independent_development_groups")
    return dict(
        actions=actions or ["retain_and_monitor"],
        ablation={
            k: rmse(r["rows"]) - rmse(scores["base"]["rows"]) for k, r in scores.items()
        },
        automatic_deletion=False,
    )


def optimize(fits, pool, arms, limits, cfg):
    """Start with one anchor per group. Incorporate supported or novel frames in rounds."""
    anchors = anchor_count(cfg, {f.parent for f in pool})
    used = pool[:anchors]
    remaining = pool[anchors:]
    batch = cfg["budget"]["batch"]
    stop = cfg["budget"]["stop_when_met"]
    history = []
    while True:
        choice, scores = rank(fits, used, arms, limits)
        ratio = scores[choice]["ratio"]
        complete = not remaining or (stop and ratio <= 1)
        step = dict(
            train=[f.id for f in used],
            choice=choice,
            ratio=ratio,
            ratios={k: v["ratio"] for k, v in scores.items()},
            picks=[],
            complete=complete,
        )
        history.append(step)
        if complete:
            return history
        # If the simple model misses limits, spend the next batch on local gaps
        # near the largest held-group errors. Recompute novelty after each pick.
        errors = {
            r["id"]: r["force_meV_A"] / limits["force_meV_A"]
            for r in scores[choice]["rows"]
        }
        for _ in range(min(batch, len(remaining))):
            tree = cKDTree(np.vstack([f.x for f in used]))
            weights = np.concatenate(
                [np.full(len(f.x), 1 + min(2, errors.get(f.id, 0))) for f in used]
            )
            values = {}
            for f in remaining:
                d, idx = tree.query(f.x)
                values[f.id] = float(np.quantile(d * weights[idx], 0.95))
            pick = max(remaining, key=lambda f: values[f.id])
            step["picks"].append(dict(id=pick.id, scores=values))
            used.append(pick)
            remaining.remove(pick)


def check_history(protocol, history):
    """Reconstruct every acquisition and check group, budget and stopping invariants."""
    cfg = protocol["policy"]
    budget = cfg["budget"]
    roles = protocol["roles"]
    pool = protocol["pool"]
    if not history or len(history) > budget["rounds"] + 1:
        raise ValueError("Unexpected optimization rounds")
    used = pool[: anchor_count(cfg, {roles[i] for i in pool})]
    for row in history:
        if row["train"] != used or row["ratio"] != row["ratios"][row["choice"]]:
            raise ValueError("Training history mismatch")
        complete = len(used) == len(pool) or (
            budget["stop_when_met"] and row["ratio"] <= 1
        )
        count = 0 if complete else min(budget["batch"], len(pool) - len(used))
        if len(row["picks"]) != count or row["complete"] != complete:
            raise ValueError("Stopping history mismatch")
        for pick in row["picks"]:
            scores = pick["scores"]
            if set(scores) != set(pool) - set(used) or scores.get(pick["id"]) != max(
                scores.values()
            ):
                raise ValueError("Invalid acquisition")
            used.append(pick["id"])
    if set(roles[i] for i in used) != set(roles[i] for i in pool):
        raise ValueError("Missing training groups")


def anchor_count(cfg, groups):
    return max(len(groups), cfg["budget"]["calibration"] * len(cfg["systems"]))
