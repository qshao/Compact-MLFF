"""Equal-label replay on stored development data."""

import numpy as np
from scipy.spatial import cKDTree

from . import design, models
from .chemistry import vocabulary
from .comparison import metrics
from .inputs import load_inputs
from .methods import stored
from .storage import inventory, write


def benchmark(config, out, seeds):
    """Keep development validation labels out of the allocation loop and freeze all predictions."""
    cfg, frames, plan = load_inputs(config)
    if cfg.get("plugins"):
        raise ValueError("Benchmark compares fixed policies. Use a configuration without plugins")
    if out.exists() or len(set(seeds)) != len(seeds) or len(seeds) < 2 or min(seeds) < 0:
        raise ValueError("Use a fresh output and at least two distinct nonnegative seeds")
    method = cfg["methods"][cfg["target"]]
    if method["engine"] != "stored" or len({len(f.atoms) for f in frames}) != 1:
        raise ValueError("Equal-cost replay requires a single stored level and fixed atom count")
    pool = [f for f in frames if f.role == "pool"]
    validation = [f for f in frames if f.role == "valid"]
    b = cfg["budget"]
    n = b["calibration"]
    count = min(
        b["rounds"] * b["batch"],
        len(pool) - len(cfg["systems"]) * n,
        b["max_calls"] - plan["initial_calls"],
    )
    unit_cost = method["cost"] * len(pool[0].atoms) ** method.get("size_exponent", 1)
    limit = cfg.get("convergence", {}).get("max_cost")
    if limit is not None:
        # The initial plan already includes the target validation labels.
        while count > 0 and plan["initial_cost"] + count * unit_cost > limit + 1e-10:
            count -= 1
    if n < 2 or count < 1:
        raise ValueError("Need calibration and at least one acquisition")
    species = vocabulary(pool)
    strategies = ["random", "diversity", "committee", "adaptive"]
    weights = {k: v["weight"] for k, v in cfg["systems"].items()}
    costs = dict.fromkeys(weights, unit_cost)

    def fit(train, width=8):
        labels = {}
        for f in train:
            e, force = stored(f.atoms, f.id)
            labels[f.id] = dict(energy=e, forces=force)
        return design.PairCalculator(design.fit(train, labels, species, cfg["cutoff"], width))

    def pick(strategy, train, remaining, probes, rng):
        if strategy == "random":
            return remaining[int(rng.integers(len(remaining)))]
        if strategy == "diversity":
            tree = cKDTree(np.vstack([f.x for f in train]))
            return max(remaining, key=lambda f: float(tree.query(f.x)[0].mean()))
        if strategy == "committee":
            committee = [fit(train, n) for n in (6, 8, 12)]

            def disagreement(f):
                forces = [models.predict(c, f.atoms)[1] for c in committee]
                return np.mean(np.var(forces, axis=0))

            return max(remaining, key=disagreement)
        feedback = fit([f for f in train if f not in probes])
        errors = {}
        for f in probes:
            e, forces = models.predict(feedback, f.atoms)
            ref, ref_forces = stored(f.atoms, f.id)
            delta = 1000 * (forces - ref_forces)
            a = cfg["accuracy"]
            errors[f.system] = max(
                1000 * abs(e - ref) / len(forces) / a["energy_meV_atom"],
                float(np.sqrt(np.mean(delta**2))) / a["force_meV_A"],
                float(abs(delta).max()) / a["worst_meV_A"],
            )
        from dataclasses import replace

        choice = design.acquire(
            [f for f in train if f not in probes],
            remaining,
            [replace(f, role="valid") for f in probes],
            errors,
            costs,
            weights,
            1,
            cfg["radius"],
        )[0]
        return next(f for f in remaining if f.id == choice["id"])

    write(
        out / "protocol.json",
        dict(
            files=plan["files"],
            strategies=strategies,
            seeds=seeds,
            additions=count,
            initial_cost=plan["initial_cost"],
            total_cost_per_arm=plan["initial_cost"] + count * unit_cost,
            max_cost=limit,
            family="pair",
            width=8,
            committee=[6, 8, 12],
            evaluation="development replay",
        ),
    )
    rows = []
    for seed in seeds:
        initial = []
        probes = []
        rng = np.random.default_rng(seed)
        for system in cfg["systems"]:
            available = [f for f in pool if f.system == system]
            sample = rng.choice(len(available), n, replace=False)
            initial.extend(available[int(index)] for index in sample)
            probes.append(initial[-1])
        for strategy in strategies:
            train = list(initial)
            remaining = [f for f in pool if f not in train]
            for _ in range(count):
                item = pick(strategy, train, remaining, probes, rng)
                train.append(item)
                remaining.remove(item)
            calc = fit(train)
            predictions = []
            for f in validation:
                e, force = models.predict(calc, f.atoms)
                predictions.append(dict(system=f.system, id=f.id, energy=e, forces=force.tolist()))
            rows.append(
                dict(
                    seed=seed,
                    strategy=strategy,
                    train=[f.id for f in train],
                    cost=len(train) * costs[train[0].system],
                    predictions=predictions,
                )
            )
    write(out / "frozen.json", rows)
    truth = {f.id: stored(f.atoms, f.id) for f in validation}
    for row in rows:
        row["systems"] = metrics(row.pop("predictions"), truth)
        row["mean_force"] = float(np.mean([s["force_meV_A"] for s in row["systems"].values()]))
    summary = {}
    for strategy in strategies:
        values = [r["mean_force"] for r in rows if r["strategy"] == strategy]
        summary[strategy] = dict(
            mean_force_meV_A=float(np.mean(values)), std_across_seeds=float(np.std(values, ddof=1))
        )
    write(out / "benchmark.json", dict(rows=rows, summary=summary, application_validated=False))
    write(out / "CONTENTS.json", inventory(out))
    return summary
