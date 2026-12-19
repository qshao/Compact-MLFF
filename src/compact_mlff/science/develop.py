"""Reversible dataset edits and development-only counterfactual comparisons."""

from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from ..auto.workflow import split
from ..study.control import cost
from ..study.storage import inventory, read, write
from .grouped import metrics
from .potential import Fits, Potential
from .workflow import prepare


def audit(out):
    out = Path(out)
    if read(out / "CONTENTS.json") != inventory(out):
        raise ValueError("Changed development evidence")
    lock = read(out / "selection.json")
    report = read(out / "development.json")
    roles = read(out / "protocol.json")["roles"]
    groups = [{roles[k] for k in lock[key]} for key in ("train", "tune", "valid")]
    if (
        report["model"] != lock["model"]
        or report["selected"] != lock["selected"]
        or report["application_validated"] is not False
        or set(lock["train"] + lock["tune"] + lock["valid"]) != set(roles)
        or any(not g for g in groups)
        or sum(map(len, groups)) != len(set.union(*groups))
        or not set(lock["retained"]) <= set(lock["train"])
    ):
        raise ValueError("Invalid selection partition")
    return report


def profile(train, score):
    features = np.array([np.r_[f.x.mean(0), f.x.std(0)] for f in train])
    distances = cdist(features, features)
    np.fill_diagonal(distances, np.inf)
    baseline = score(train, "base")
    rows = []
    for i, f in enumerate(train):
        j = int(distances[i].argmin())
        other = train[j]
        a = f.atoms
        d = float(distances[i, j])
        gap = abs(a.get_potential_energy() - other.atoms.get_potential_energy()) / len(
            a
        )
        net = float(np.linalg.norm(a.get_forces().mean(0)))
        rows.append(
            dict(
                id=f.id,
                neighbor=other.id,
                distance=d,
                energy_gap_eV_atom=gap,
                mean_force_eV_A=net,
                review=bool(net > 0.01 or (d < 0.01 and gap > 0.05)),
                omission_delta=score([g for g in train if g != f], "base") - baseline,
            )
        )
    retained = train.copy()
    radius = float(np.median([r["distance"] for r in rows]))
    for row in sorted(rows, key=lambda r: r["omission_delta"]):
        f = next(g for g in train if g.id == row["id"])
        trial = [g for g in retained if g != f]
        if (
            row["distance"] <= radius
            and not row["review"]
            and row["neighbor"] in [g.id for g in trial]
            and any(g.parent == f.parent and g.system == f.system for g in trial)
            and score(trial, "base") <= baseline
        ):
            retained = trial
    return rows, retained


def queue(frames, known, cfg, units, protected):
    """Never query candidate energies or forces. Recompute novelty after each pick."""
    pending = [
        f
        for f in frames
        if f.role == "pool" and f not in known and f.parent not in protected
    ]
    selected = []
    spent = 0
    anchors = known.copy()
    while pending:
        options = []
        for f in pending:
            price = cost(cfg, f, cfg["target"])
            if spent + price > units:
                continue
            novelty = min(np.linalg.norm(f.x.mean(0) - g.x.mean(0)) for g in anchors)
            count = sum(g.system == f.system for g in anchors)
            options.append(
                (float(novelty / (price * np.sqrt(1 + count))), f.id, price, f)
            )
        if not options:
            break
        score, key, price, f = max(options)
        pending.remove(f)
        selected.append(dict(id=key, cost=price, priority=score))
        anchors.append(f)
        spent += price
    return dict(proposals=selected, planned_cost=spent, live_calls=0)


def stress_test(a, calc):
    rows = []
    for scale in (0.85, 1.0, 1.15):
        b = a.copy()
        if b.pbc.all():
            b.set_cell(b.cell * scale, scale_atoms=True)
        else:
            b.positions *= scale
        b.calc = calc
        f = b.get_forces()
        rows.append(
            dict(
                scale=scale,
                energy_eV_atom=b.get_potential_energy() / len(b),
                peak_eV_A=float(abs(f).max()),
                net_eV_A=float(np.linalg.norm(f.sum(0))),
            )
        )
    return rows


def run(config, out, budget=0.0, polar_steps=0, prior=None):
    if not 0 <= budget < np.inf or polar_steps < 0:
        raise ValueError("Invalid budget or steps")
    protocol, pool, valid, frames = prepare(config, {})
    train, tune = split(pool, 17)
    cfg = protocol["policy"]
    arms = protocol["arms"]
    fits = Fits(train, cfg["cutoff"])

    def score(data, name):
        arm = arms[name]
        return float(
            metrics(fits.errors(tune, fits.fit(data, arm), arm), cfg["accuracy"])[
                "ratio"
            ]
        )

    pref = {}
    if prior:
        prior = Path(prior)
        audit(prior)
        old = read(prior / "protocol.json")
        prev = read(prior / "selection.json")
        if (
            old["domain"] != protocol["domain"]
            or old["policy"].get("chemistry") != cfg.get("chemistry")
            or old["policy"]["accuracy"] != cfg["accuracy"]
            or {old["roles"][key] for key in old["pool"]}
            & {f.parent for f in tune + valid}
            or old["policy"]["methods"][old["policy"]["target"]]
            != cfg["methods"][cfg["target"]]
            or set(prev["used_hashes"]) & {f.digest for f in tune + valid}
        ):
            raise ValueError("Incompatible or overlapping prior")
        pref = prev["tuning"]["full"]
    out = Path(out)
    out.mkdir(parents=True)
    protocol.update(planning_budget=budget, polar_steps=polar_steps)
    write(out / "protocol.json", protocol)
    rows, retained = profile(train, score)
    sets = dict(full=train, pruned=retained)
    table = {key: {k: score(data, k) for k in arms} for key, data in sets.items()}
    # Historical tuning acts only inside the 1% near-tie interval.
    best = min(v for scores in table.values() for v in scores.values())
    _, _, _, which, name = min(
        (pref.get(k, np.inf), len(sets[key]), v, key, k)
        for key, scores in table.items()
        for k, v in scores.items()
        if v <= best * 1.01
    )
    arm = arms[name]
    chosen = sets[which]
    spec = fits.fit(chosen, arm)
    write(out / "potential.json", spec)
    if polar_steps:
        from .polar import Polar, fit

        polar = fit(train, cfg["cutoff"], polar_steps)
        write(out / "polar.json", polar)

    def ids(data):
        return [f.id for f in data]

    lock = dict(
        train=ids(train),
        tune=ids(tune),
        valid=ids(valid),
        retained=ids(retained),
        selected=which,
        model=name,
        tuning=table,
        prior_scores=pref,
        used_hashes=[f.digest for f in pool],
        profile=rows,
        allocation=queue(frames, train, cfg, budget, {f.parent for f in tune + valid}),
        base_pruning_effect=table["pruned"]["base"] - table["full"]["base"],
        density_effect=table["full"]["density"] - table["full"]["base"],
    )
    write(out / "selection.json", lock)
    transfer = {}
    for system in sorted({f.system for f in pool}):
        other = [f for f in pool if f.system != system]
        target = [f for f in pool if f.system == system]
        if other:
            baseline = arms["base"]
            transfer[system] = metrics(
                fits.errors(target, fits.fit(other, baseline), baseline),
                cfg["accuracy"],
            )
    report = dict(
        scope="development",
        selected=which,
        model=name,
        application_validated=False,
        transfer_base=transfer,
        validation=metrics(fits.errors(valid, spec, arm), cfg["accuracy"]),
        extrapolation=stress_test(train[0].atoms, Potential(spec)),
    )
    if polar_steps:
        calc = Polar(polar)
        report["polar_extrapolation"] = stress_test(train[0].atoms, calc)
        errors = []
        for f in valid:
            b = f.atoms.copy()
            b.calc = calc
            errors.append((b.get_forces() - f.atoms.get_forces()).ravel())
        report["polar_force_meV_A"] = float(
            1000 * np.sqrt(np.mean(np.concatenate(errors) ** 2))
        )
    write(out / "development.json", report)
    write(out / "CONTENTS.json", inventory(out))
    return audit(out)
