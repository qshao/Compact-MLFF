"""Cost ledger, environment coverage and bounded stopping policy."""

import numpy as np
from scipy.spatial import cKDTree

from .chemistry import compositions, vocabulary
from .design import calibration
from .schema import fields, number


def validate_policy(cfg):
    if "convergence" in cfg:
        c = cfg["convergence"]
        fields(c, [], ["max_cost", "coverage", "patience", "min_gain_per_cost"])
        for k, v in c.items():
            number(v, k, k == "patience")
        if c.get("coverage", 1) > 1 or ("min_gain_per_cost" in c and "patience" not in c):
            raise ValueError("Use a coverage fraction <=1 and patience for plateau detection")
    if "fidelity" in cfg:
        m = cfg["fidelity"]
        fields(m, ["low", "audit_every", "radius"], ["width"])
        number(m["audit_every"], "audit_every", True)
        number(m["radius"], "radius")
        if not 2 <= number(m.get("width", 12), "width", True) <= 256:
            raise ValueError("Invalid correction width")
        if (
            m["low"] == cfg["target"]
            or set(cfg["methods"]) != {m["low"], cfg["target"]}
            or cfg["methods"][m["low"]]["cost"] >= cfg["methods"][cfg["target"]]["cost"]
        ):
            raise ValueError("Adaptive fidelity needs one cheaper method and a target")
    if (
        cfg.get("chemistry", {}).get("variable_composition")
        and len(cfg["methods"]) > 1
        and "fidelity" not in cfg
    ):
        raise ValueError("Variable compositions require matched delta learning or a single method")


def cost(cfg, f, name):
    method = cfg["methods"][name]
    return float(method["cost"] * len(f.atoms) ** method.get("size_exponent", 1))


def initial(cfg, frames):
    anchors = []
    for system in cfg["systems"]:
        anchors.extend(
            calibration(
                [f for f in frames if f.system == system and f.role == "pool"],
                cfg["budget"]["calibration"],
            )
        )
    species = vocabulary(frames)
    if np.linalg.matrix_rank(compositions(anchors, species)) < np.linalg.matrix_rank(
        compositions(frames, species)
    ):
        raise ValueError(
            "Calibration anchors do not span all compositions. Split systems or add anchors."
        )
    estimate = sum(cost(cfg, f, n) for f in anchors for n in cfg["methods"])
    estimate += sum(cost(cfg, f, cfg["target"]) for f in frames if f.role == "valid")
    if estimate > cfg.get("convergence", {}).get("max_cost", np.inf):
        raise ValueError(f"Initial calls require {estimate} relative cost units")
    return anchors, estimate


def coverage(training, probe, radius):
    tree = cKDTree(np.vstack([f.x for f in training]))
    return {
        s: float(np.mean(tree.query(np.vstack([f.x for f in probe if f.system == s]))[0] <= radius))
        for s in sorted({f.system for f in probe})
    }


def observe(cfg, training, validation, ledger, step, history):
    c = cfg.get("convergence", {})
    step["coverage"] = coverage(training, validation, cfg["radius"])
    step["cost"] = ledger.debit
    ratio = min(m["worst_ratio"] for m in step["models"])
    step["best_ratio"] = ratio
    step["plateau"] = 0
    if history:
        prev = history[-1]
        improvement = min(h["best_ratio"] for h in history) - ratio
        step["gain_per_cost"] = improvement / max(1.0e-15, ledger.debit - prev["cost"])
        if step["gain_per_cost"] <= c.get("min_gain_per_cost", 0.0):
            step["plateau"] = prev["plateau"] + 1
    if "patience" in c and step["plateau"] >= c["patience"]:
        return "DIMINISHING_RETURNS"
    if ledger.debit >= c.get("max_cost", np.inf):
        return "COST_LIMIT"
    return None


def allocate(cfg, ledger, active, remaining, validation, ratios, costs, weights, chosen, router):
    """Reprice and re-rank feasible points after each commitment, before calling an engine."""
    from .design import acquire

    money = cfg.get("convergence", {}).get("max_cost", np.inf) - ledger.debit
    calls = cfg["budget"]["max_calls"] - len(ledger.used)
    from compact_mlff.plugins import resolve

    scorer = resolve(cfg, "acquisition")
    funded = []
    candidates = list(remaining)
    known = list(active)
    for _ in range(cfg["budget"]["batch"]):
        prices, routes = {}, {}
        for f in candidates:
            route = router.route(f, len(funded)) if router else dict(method=chosen, reason="fixed")
            amount = cost(cfg, f, route["method"])
            if route.get("paired"):
                amount += cost(cfg, f, router.low)
            if amount <= money + 1e-10 and calls >= 1 + int(route.get("paired", False)):
                prices[f.id] = amount
                routes[f.id] = route
        pool = [f for f in candidates if f.id in prices]
        if not pool:
            break
        floor = cfg.get("convergence", {}).get("coverage", 0.0)
        if floor:
            current = coverage(known, validation, cfg["radius"])
            missing = [f for f in pool if current[f.system] < floor]
            if missing:
                pool = missing
        pick = acquire(
            known,
            pool,
            validation,
            ratios,
            costs,
            weights,
            1,
            cfg["radius"],
            prices=prices,
            scorer=scorer,
        )[0]
        f = next(f for f in pool if f.id == pick["id"])
        route = routes[f.id]
        money -= prices[f.id]
        calls -= 1 + int(route.get("paired", False))
        funded.append(dict(pick, route=route, reserved_cost=prices[f.id]))
        known.append(f)
        candidates.remove(f)
        if route.get("paired"):
            break
    return funded
