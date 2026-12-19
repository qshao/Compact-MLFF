"""Bounded study controller. The only labels used for acquisition feedback are development labels."""

import sys
from pathlib import Path

import ase
import numpy as np
import scipy
import yaml

from compact_mlff.data.split import sha256
from compact_mlff.physics.base import content_hash

from . import models
from .bundle import device, package
from .inputs import load_inputs
from .methods import Ledger, compare, fingerprints
from .storage import write
from .trials import assess_candidates


def execute(cfg, frames, plan, out, gpu):
    budget = cfg["budget"]
    methods = fingerprints(cfg, out, gpu)
    code = {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}
    from compact_mlff import plugins

    code["../plugins.py"] = sha256(Path(plugins.__file__))
    scorer = plugins.resolve(cfg, "model")
    contract = dict(
        plugins=plugins.identities(cfg),
        policy=cfg,
        plan=plan,
        methods=methods,
        source=code,
        gpu=gpu,
        versions=dict(
            ase=ase.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            pyyaml=yaml.__version__,
            python=sys.version.split()[0],
        ),
    )
    write(out / "contract.json", contract)
    target = cfg["target"]
    ledger = Ledger(out, cfg, gpu, methods)
    validation = [f for f in frames if f.role == "valid"]
    pool = [f for f in frames if f.role == "pool"]
    from . import control

    training, _ = control.initial(cfg, frames)
    decision = compare(cfg, training, ledger)
    router = None
    if "fidelity" in cfg:
        from .fidelity import Router

        router = Router(cfg, ledger, training)
        decision["selected"] = target
        decision["adaptive"] = dict(low=router.low, checks=list(router.events), safe=router.safe)
    chosen = decision["selected"]
    offset = decision["methods"][chosen]["offset_eV_atom"]
    write(out / "level.json", decision)
    print("Training label method", chosen, file=sys.stderr, flush=True)
    reference = {f.id: ledger.get(f, target) for f in validation}
    remaining = [f for f in pool if f not in training]
    weights = {k: s["weight"] for k, s in cfg["systems"].items()}
    costs = {
        k: float(
            np.mean(
                [
                    len(f.atoms) ** cfg["methods"][chosen].get("size_exponent", 1)
                    for f in pool
                    if f.system == k
                ]
            )
        )
        * cfg["methods"][chosen]["cost"]
        for k in weights
    }
    history = []
    for i in range(budget["rounds"] + 1):
        folder = out / f"iteration-{i}"
        labels = {}
        provenance = methods[chosen]
        if router:
            labels, snapshot = router.snapshot(training)
            write(folder / "fidelity.json", snapshot)
            provenance = content_hash(dict(methods=methods, history=snapshot))
        else:
            for f in training:
                raw = ledger.get(f, chosen)
                labels[f.id] = dict(raw, energy=raw["energy"] + len(f.atoms) * offset)
        active = [f for f in training if f.id in labels]
        write(
            folder / "dataset.json",
            dict(
                train=list(labels),
                valid=list(reference),
                training_sha256=content_hash(labels),
                validation_sha256=content_hash(reference),
                method=provenance,
                offset_eV_atom=offset,
            ),
        )
        candidates = assess_candidates(
            folder, cfg, active, labels, validation, reference, provenance, i, scorer
        )
        best = models.smallest(candidates) or min(candidates, key=lambda c: c["worst_ratio"])
        print(
            f"Iteration {i}, {len(active)} training frames, best error ratio {best['worst_ratio']:.3g}",
            file=sys.stderr,
            flush=True,
        )
        step = dict(
            iteration=i,
            training=len(active),
            calls=len(ledger.used),
            models=candidates,
            feedback=best["name"],
            acquired=[],
        )
        limit = control.observe(cfg, active, validation, ledger, step, history)
        if router:
            step["fidelity"] = dict(
                safe=router.safe, checks=list(router.events), sources=snapshot["sources"]
            )
        history.append(step)
        if (
            best["passed"]
            and budget["stop_when_met"]
            and min(step["coverage"].values()) >= cfg.get("convergence", {}).get("coverage", 0.0)
        ):
            stop = "TARGETS_MET"
        elif limit:
            stop = limit
        elif not remaining and "sampling" not in cfg and "generation" not in cfg:
            stop = "POOL_EXHAUSTED"
        elif len(ledger.used) >= budget["max_calls"]:
            stop = "CALL_LIMIT"
        elif i == budget["rounds"]:
            stop = "ROUND_LIMIT"
        else:
            ratios = {s: k["ratio"] for s, k in best["systems"].items()}
            if "generation" in cfg:
                from .generation import propose as generate

                generated, step["generation"] = generate(
                    cfg,
                    pool,
                    active,
                    remaining + validation + [f for f in training if f not in active],
                    i,
                    ratios,
                    cfg["methods"][chosen],
                    probes=validation,
                    previous=history[-2].get("generation") if i else None,
                )
                write(
                    folder / "generation.json",
                    dict(
                        step["generation"],
                        structures={
                            f.id: dict(
                                numbers=f.atoms.numbers.tolist(),
                                positions=f.atoms.positions.tolist(),
                                cell=f.atoms.cell.array.tolist(),
                                pbc=f.atoms.pbc.tolist(),
                            )
                            for f in generated
                        },
                    ),
                )
                remaining.extend(generated)
            if "sampling" in cfg:
                if {"md_guard", "drift_meV_atom"} & set(
                    best.get("profile", {}).get("rejected", [])
                ):
                    stop = "UNSAFE_MD_STABILITY"
                    write(folder / "choice.json", step)
                    break
                if best["fd_error_eV_A"] > 0.005:
                    stop = "UNSAFE_MD_DERIVATIVE"
                    write(folder / "choice.json", step)
                    break
                from .sampling import propose

                generated, step["sampling"] = propose(
                    folder, cfg, active, remaining, validation, best, costs, weights
                )
                remaining.extend(generated)
            if not remaining:
                stop = "POOL_EXHAUSTED"
                write(folder / "choice.json", step)
                break
            step["acquired"] = control.allocate(
                cfg, ledger, active, remaining, validation, ratios, costs, weights, chosen, router
            )
            if not step["acquired"]:
                stop = "NO_FUNDED_SELECTION"
                write(folder / "choice.json", step)
                break
            write(folder / "choice.json", step)
            for pick in step["acquired"]:
                item = next(f for f in remaining if f.id == pick["id"])
                if router:
                    router.apply(item, pick["route"])
                training.append(item)
                remaining.remove(item)
            continue
        write(folder / "choice.json", step)
        break
    winner = models.eligible(history, cfg)
    if winner:
        package(out, cfg, decision, plan["domain"], winner, cfg["scope"])
    report = dict(
        scope=cfg["scope"],
        status=("SYNTHETIC_MATCH" if cfg["scope"] == "SYNTHETIC_TEST_ONLY" else "DEVELOPMENT_MATCH")
        if winner
        else "NO_MATCH",
        stop=stop,
        history=history,
        method=decision,
        winner=winner,
        application_validated=False,
        calls=len(ledger.used),
        cost=ledger.debit,
        label_seconds=sum(point["seconds"] for point in ledger.used.values()),
        warnings=sum(len(point["raw"].get("warnings", [])) for point in ledger.used.values()),
        contract=sha256(out / "contract.json"),
    )
    write(out / "report.json", report)
    return report


def run(config, out, gpu=None, resume=False):
    import fcntl

    from .report import publish

    cfg, frames, plan = load_inputs(config)
    if plan["gpu"] != (gpu is not None):
        raise ValueError("Use study submit for GPU studies and study run for CPU studies")
    if resume and not (out / "contract.json").is_file():
        raise ValueError("Missing original study contract")
    if out.exists() and not resume:
        raise ValueError("Choose a fresh output folder or resume the same study")
    out.mkdir(parents=True, exist_ok=resume)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume and (out / "CONTENTS.json").exists():
            raise ValueError("Study already completed. Use study verify.")
        with device(gpu):
            report = execute(cfg, frames, plan, out, gpu)
        publish(out, report)
        return dict(
            status=report["status"],
            method=report["method"]["selected"],
            model=report["winner"]["name"] if report["winner"] else None,
            scope=report["scope"],
            report=str(out / "report.html"),
        )
