"""Development-only P20–P28 campaign with frozen inputs and restartable stages."""

from pathlib import Path
import fcntl, platform, sys
import ase
import numpy as np
import scipy
from ase.io import write as export
from ..data.split import sha256
from ..physics.base import content_hash
from ..physics.water import infer_molecules
from ..portable.checks import validate
from ..study.control import cost
from ..study.inputs import load_inputs
from ..study.storage import read, write, inventory
from .potential import Fits, Potential
from .bundle import bundle
from . import grouped, probes


def candidates(properties):
    base = dict(
        width=8, ridge=0.0001, relative=0.0, embedded=False, stress=False, dipole=False
    )
    rich = dict(base, width=12, embedded=True)
    arms = dict(
        base=base,
        wide=dict(base, width=12),
        density=rich,
        regularized=dict(rich, ridge=0.01),
        relative=dict(rich, relative=5.0),
    )
    for key in ("stress", "dipole"):
        if key in properties:
            arms[key] = dict(rich, **{key: True})
            arms["combined"] = dict(arms["relative"], **{key: True})
    return arms


def prepare(path, options):
    cfg, frames, plan = load_inputs(path, check_engines=False)
    if (
        cfg["scope"] != "development"
        or cfg["methods"][cfg["target"]]["engine"] != "stored"
    ):
        raise ValueError("Require stored development labels")
    if {"plugins", "search", "generation", "sampling", "fidelity"} & set(cfg) or set(
        cfg.get("convergence", {})
    ) - {"max_cost"}:
        raise ValueError(
            "Scientific replay uses its own fixed model grid and stopping policy"
        )
    if len({f.atoms.get_chemical_formula() for f in frames}) != 1:
        raise ValueError("Use one composition per campaign")
    p = dict(
        seeds=[17, 41, 73],
        steps=32,
        stride=4,
        temperature_K=300.0,
        dt_fs=0.25,
        max_drift_meV_atom=1.0,
        water=False,
        attempts=8,
        margin=5.0,
        checks={},
    )
    if set(options) - set(p):
        raise ValueError("Unsupported campaign option")
    p.update(options)
    if (
        not p["seeds"]
        or len(set(p["seeds"])) != len(p["seeds"])
        or any(type(v) != int or v < 0 for v in p["seeds"])
        or type(p["water"]) != bool
    ):
        raise ValueError("Specify unique nonnegative seeds and boolean water mode")
    if (
        any(type(p[k]) != int for k in ("steps", "stride", "attempts"))
        or not (
            10 <= p["steps"] and 1 <= p["stride"] <= p["steps"] and 1 <= p["attempts"]
        )
        or any(
            not 0 < p[k] < np.inf
            for k in ("temperature_K", "dt_fs", "max_drift_meV_atom", "margin")
        )
    ):
        raise ValueError("Invalid MD, exploration or effect limits")
    pool, valid = grouped.partition(frames, cfg, p["seeds"][0])
    if p["water"]:
        for f in frames:
            infer_molecules(f.atoms)
    labels = [set(f.atoms.calc.results) for f in pool + valid]
    for key in ("stress", "dipole"):
        if any(key in r for r in labels):
            if not all(key in r for r in labels) or (key == "stress") != bool(
                pool[0].atoms.pbc.all()
            ):
                raise ValueError("Use complete compatible auxiliary labels")
            for f in pool + valid:
                a = f.atoms
                value = a.get_stress() if key == "stress" else a.get_dipole_moment()
                if not np.isfinite(value).all() or value.shape != (
                    (6,) if key == "stress" else (3,)
                ):
                    raise ValueError("Invalid auxiliary labels")
    arms = candidates(labels[0])
    root = Path(__file__).resolve().parents[1]
    files = [
        f
        for d in (
            "science",
            "study",
            "portable",
            "evaluation",
            "uncertainty",
            "physics",
        )
        for f in (root / d).glob("*.py")
    ]
    contract = dict(
        scope="development",
        options=p,
        arms=arms,
        policy=cfg,
        inputs=plan["files"],
        domain=plan["domain"],
        code={str(f.relative_to(root)): sha256(f) for f in files},
        versions=[
            sys.version,
            ase.__version__,
            np.__version__,
            scipy.__version__,
            platform.machine(),
        ],
        pool=[f.id for f in pool],
        valid=[f.id for f in valid],
        roles={f.id: f.parent for f in pool + valid},
        stored_calls=len(pool) + len(valid),
        cost_per_frame=cost(cfg, pool[0], cfg["target"]),
        debit=sum(cost(cfg, f, cfg["target"]) for f in pool + valid),
        live_calls=0,
    )
    return contract, pool, valid, frames


def stage(path, contract, callback):
    if path.exists():
        obj = read(path)
        if obj["contract"] != contract or content_hash(obj["result"]) != obj["digest"]:
            raise ValueError("Changed stage receipt")
        return obj["result"]
    result = callback()
    write(path, dict(contract=contract, result=result, digest=content_hash(result)))
    return result


def decide(cv, quality, validation, physics, application, md):
    failed = []
    if cv["scores"][cv["choice"]]["ratio"] > 1:
        failed.append("pool_cross_validation")
    if validation["ratio"] > 1:
        failed.append("validation")
    if not physics["passed"]:
        failed.append("physics")
    if any(x["reference_issue"] for x in quality["records"]):
        failed.append("reference")
    if any(not x["passed"] for x in application.values()):
        failed.append("application")
    if any(not x["passed"] for x in md):
        failed.append("dynamics")
    return dict(
        status="NO_MATCH" if failed else "DEVELOPMENT_MATCH",
        failed=failed,
        application_validated=False,
        confirmation="not_performed",
        live_selection=False,
    )


def campaign(config, out, *, resume=False, **options):
    out = Path(out)
    contract, pool, valid, all_frames = prepare(Path(config), options)
    if resume and not (out / "protocol.json").exists():
        raise ValueError("Original campaign required")
    out.mkdir(parents=True, exist_ok=resume)
    with (out / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(out / "protocol.json", contract)
        if (out / "CONTENTS.json").exists():
            return verify_campaign(out)
        h = content_hash(contract)

        def run(name, fn):
            print("Scientific replay", name, file=sys.stderr, flush=True)
            return stage(out / (name + ".json"), h, fn)

        p = contract["options"]
        seeds = p["seeds"]
        cfg = contract["policy"]
        fits = Fits(pool, cfg["cutoff"])
        limits = cfg["accuracy"]
        arms = contract["arms"]
        rounds = run(
            "optimization",
            lambda: grouped.optimize(
                fits,
                pool,
                arms,
                limits,
                cfg,
            ),
        )
        selected = rounds[-1]["train"]
        pool = [f for f in pool if f.id in selected]
        cv = run(
            "nested",
            lambda: grouped.nested(fits, pool, arms, limits, seeds[0], p["margin"]),
        )
        if rounds[-1]["choice"] != cv["choice"]:
            raise ValueError("Selection replay mismatch")
        arm = arms[cv["choice"]]
        quality = run(
            "quality",
            lambda: grouped.influence(
                fits, pool, arm, cv["scores"][cv["choice"]], limits, cfg["radius"]
            ),
        )
        curve = run(
            "learning",
            lambda: grouped.curves(
                fits, pool, arm, seeds, cost(cfg, pool[0], cfg["target"])
            ),
        )
        advice = run("diagnosis", lambda: grouped.diagnose(cv, quality, curve))
        spec = run("frozen", lambda: fits.fit(pool, arm))

        def explore():
            models = [
                Potential(fits.fit(pool, arms[k])) for k in ("base", "wide", "density")
            ]
            proposals = probes.explore(
                pool, all_frames, models, seeds[0], p["attempts"]
            )
            path = out / "proposals.extxyz"
            if proposals:
                export(path, proposals)
            return dict(
                attempts=p["attempts"],
                selected=len(proposals),
                digest=sha256(path) if proposals else None,
                live_calls=0,
            )

        run("exploration", explore)

        def assess():
            rows = fits.errors(valid, spec, arm)
            return dict(
                rows=rows,
                **grouped.metrics(rows, limits),
                transfer=probes.transfer(fits, pool, valid, arms, limits),
            )

        validation = run("validation", assess)
        physics = run("physics", lambda: probes.physics(spec, valid, seeds[0]))
        application = run(
            "application",
            lambda: (
                validate(Potential(spec), [f.atoms for f in valid], p["checks"])
                if p["checks"]
                else {}
            ),
        )
        md = []
        for n, (g, _, test) in enumerate(grouped.folds(valid)):
            md.append(
                run(
                    f"md-{n}",
                    lambda test=test, n=n: probes.run_md(
                        spec, test[0], p, seeds[n % len(seeds)]
                    ),
                )
            )
        decision = decide(cv, quality, validation, physics, application, md)
        summary = dict(
            winner=bundle(
                out,
                contract,
                cv["choice"],
                spec,
                not decision["failed"],
                selected,
                create=True,
            ),
            **decision,
            choice=cv["choice"],
            metrics=validation["systems"],
            paired=cv["paired"],
            actions=advice["actions"],
            protocol=h,
            scope="development",
            md_runs=len(md),
            stored_calls=len(selected) + len(valid),
            debit=contract["cost_per_frame"] * (len(selected) + len(valid)),
            live_calls=0,
        )
        write(out / "science.json", summary)
        write(out / "CONTENTS.json", inventory(out))
        return verify_campaign(out)


def verify_campaign(out):
    out = Path(out)
    if any(f.is_symlink() for f in out.rglob("*")) or inventory(out) != read(
        out / "CONTENTS.json"
    ):
        raise ValueError("Changed scientific campaign")
    contract = read(out / "protocol.json")
    h = content_hash(contract)
    result = read(out / "science.json")

    def fetch(name):
        obj = read(out / (name + ".json"))
        if obj["contract"] != h or obj["digest"] != content_hash(obj["result"]):
            raise ValueError("Stage mismatch")
        return obj["result"]

    groups = contract["roles"]
    rounds = fetch("optimization")
    grouped.check_history(contract, rounds)
    selected = rounds[-1]["train"]
    if (
        not set(selected) <= set(contract["pool"])
        or len(selected) != len(set(selected))
        or not rounds[-1]["complete"]
    ):
        raise ValueError("Invalid training selection")
    train = {groups[i] for i in selected}
    valid = {groups[i] for i in contract["valid"]}
    if (
        train & valid
        or result["protocol"] != h
        or result["md_runs"] != len(valid)
        or contract["stored_calls"] > contract["policy"]["budget"]["max_calls"]
    ):
        raise ValueError("Invalid protocol or data split")
    cv = fetch("nested")
    if (
        rounds[-1]["choice"] != cv["choice"]
        or {o["group"] for o in cv["outer"]} != train
        or any(set(o["train"]) != train - {o["group"]} for o in cv["outer"])
    ):
        raise ValueError("Invalid outer folds")
    limits = contract["policy"]["accuracy"]
    for name, report in cv["scores"].items():
        if {r["id"] for r in report["rows"]} != set(selected) or grouped.metrics(
            report["rows"], limits
        )["ratio"] != report["ratio"]:
            raise ValueError("Inconsistent cross-validation metrics")
    validation = fetch("validation")
    recalculated = grouped.metrics(validation["rows"], limits)
    if any(validation[k] != v for k, v in recalculated.items()):
        raise ValueError("Invalid validation metrics")
    if [r["id"] for r in validation["rows"]] != contract["valid"] or fetch("frozen")[
        "basis"
    ]["width"] != contract["arms"][cv["choice"]]["width"]:
        raise ValueError("Changed evaluation identity")
    exp = fetch("exploration")
    if exp["selected"] and sha256(out / "proposals.extxyz") != exp["digest"]:
        raise ValueError("Proposals changed")
    fetch("learning")
    md = [fetch(f"md-{n}") for n in range(len(valid))]
    if {groups[r["initial"]] for r in md} != valid:
        raise ValueError("Missing dynamics group")
    expected = decide(
        cv, fetch("quality"), validation, fetch("physics"), fetch("application"), md
    )
    expected.update(
        winner=bundle(
            out,
            contract,
            cv["choice"],
            fetch("frozen"),
            not expected["failed"],
            selected,
        ),
        choice=cv["choice"],
        metrics=validation["systems"],
        paired=cv["paired"],
        actions=fetch("diagnosis")["actions"],
        protocol=h,
        scope="development",
        md_runs=len(md),
        stored_calls=len(selected) + len(contract["valid"]),
        debit=contract["cost_per_frame"] * (len(selected) + len(contract["valid"])),
        live_calls=0,
    )
    if result != expected:
        raise ValueError("Changed scientific decision")
    return dict(verified=True, **result)
