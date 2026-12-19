"""Bounded automatic neural search. Group-disjoint tuning and one locked development evaluation."""

import fcntl
import json
import platform
import sys
from pathlib import Path

import numpy as np
from ase.io import write as export

from ..data.split import sha256
from ..physics.base import content_hash
from ..portable.checks import validate
from ..science import probes
from ..science import workflow as science
from ..science.potential import Fits
from ..study.bundle import device as lease
from ..study.storage import inventory, read, write
from ..uncertainty.revision import reference_audit
from . import measure, search
from .decision import decision, reject, verify_auto
from .policy import settings, split


def setup(config, p, device):
    import torch

    protocol, pool, valid, frames = science.prepare(
        config, dict(**p["md"], seeds=p["seeds"], attempts=p["attempts"])
    )
    train, tune = split(pool, p["seeds"][0])
    if p["curation"] is not None:
        from ..portfolio.coverage import analyze

        protocol["curation"] = analyze(
            train, tune, valid, frames, protocol, p["curation"]
        )
        train = [f for f in train if f.id in protocol["curation"]["retained"]]
    if p["race"] is not None:
        from ..runtime.race import preflight

        if not train[0].atoms.pbc.all() or p["native_threads"]:
            raise ValueError(
                "LAMMPS timing requires a periodic study and a single timing objective"
            )
        protocol["engines"] = preflight(p["race"])
    if p["native_teachers"] and (
        device != "cuda"
        or any(
            protocol["policy"]["models"].get(name, {}).get("family")
            not in ("nep", "qnep", "mace", "mace_les")
            for name in p["native_teachers"]
        )
    ):
        raise ValueError("Use a GPU and configured native teachers")
    hardware = (
        torch.cuda.get_device_name()
        if device == "cuda"
        else platform.processor() or platform.machine()
    )
    protocol.update(
        auto=p,
        hardware=device + ":" + hardware,
        torch=str(torch.__version__),
        signature=search.characterize(train),
        train=[f.id for f in train],
        tune=[f.id for f in tune],
    )
    if p["compactops"] is not None:
        import compactops
        from compactops.native import library

        ops = p["compactops"]
        if device != "cuda" and (ops["backend"] == "cuda" or ops["graph"]):
            raise ValueError("Select a CUDA device for CUDA operators or graphs")
        protocol["code"].update(
            {
                "compactops/" + f.name: sha256(f)
                for f in Path(compactops.__file__).parent.glob("*.py")
            }
        )
        if device == "cuda" and ops["backend"] != "torch":
            try:
                protocol["compactops_library"] = sha256(Path(library()._name))
            except (ValueError, OSError):
                if ops["backend"] == "cuda":
                    raise
                protocol["compactops_library"] = None
    if p["curation"] is not None or p["race"] is not None:
        for folder in ("portfolio", "runtime"):
            protocol["code"].update(
                {
                    folder + "/" + f.name: sha256(f)
                    for f in (Path(__file__).parents[1] / folder).glob("*.py")
                }
            )
    protocol["code"].update(
        {"auto/" + f.name: sha256(f) for f in Path(__file__).parent.glob("*.py")}
    )
    if p["native_threads"]:
        from ..runtime import bridge
        from ..runtime.search import library

        protocol["runtime_sha256"] = sha256(library())
        protocol["code"].update(
            {
                "runtime/" + f.name: sha256(f)
                for f in Path(bridge.__file__).parent.glob("*.py")
            }
        )
    return protocol, train, tune, valid, frames


def automate(config, out, options=None, *, gpu=None, resume=False, database=None):
    from importlib.util import find_spec

    if find_spec("torch") is None:
        raise ImportError("Install the neural extra or use an environment with PyTorch")
    p = settings({} if options is None else options)
    out = Path(out)
    if resume and not (out / "protocol.json").exists():
        raise ValueError("Original neural protocol required")
    if database and Path(database).resolve().is_relative_to(out.resolve()):
        raise ValueError("Keep the shared trial database outside the campaign")
    with lease(gpu):
        device = "cpu" if gpu is None else "cuda"
        protocol, train, tune, valid, frames = setup(config, p, device)
        if p.get("race"):
            protocol["race_gpu"] = gpu
        out.mkdir(exist_ok=resume, parents=True)
        with (out / "auto.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            grid = search.catalog(protocol["policy"]["cutoff"], p["grid"])
            if p["efficiency"]:
                base = grid["radial-8"]
                grid["short-radial"] = dict(base, cutoff=0.8 * base["cutoff"])
                policy = protocol["policy"]
                protocol["signature"]["method"] = policy["methods"][policy["target"]][
                    "id"
                ]
                protocol["signature"]["timing"] = (
                    "lammps"
                    if p["race"]
                    else "native"
                    if p["native_threads"]
                    else "torch"
                )
            protocol["grid"] = grid
            protocol["recommendation"] = (
                read(out / "protocol.json")["recommendation"]
                if resume
                else search.recommend(
                    database,
                    protocol["signature"],
                    protocol["hardware"],
                    grid,
                    p["candidates"],
                )
            )
            from .neural import Residual

            width = len(protocol["signature"]["elements"])
            dummy = {
                "basis": {
                    "species": list(range(width)),
                    "cutoff": protocol["policy"]["cutoff"],
                    "width": 12,
                },
                "weights": [0.0] * (1 + 6 * width * (width + 1)),
            }
            counts = {
                name: sum(t.numel() for t in Residual(spec, dummy).parameters())
                for name, spec in grid.items()
            }
            protocol["parameter_counts"] = counts
            rec = protocol["recommendation"]
            rec["selected"] = [
                name for name in rec["selected"] if counts[name] <= p["max_parameters"]
            ]
            if p["native_threads"]:
                from ..runtime.search import eligible

                rec["selected"] = [
                    key for key in rec["selected"] if eligible(grid[key], width)
                ]
            if len(rec["selected"]) < 2:
                raise ValueError("Parameter limit leaves fewer than two candidates")
            write(out / "protocol.json", protocol)
            if not (out / "CONTENTS.json").exists():
                execute(out, protocol, train, tune, valid, frames, device)
            result = verify_auto(out)
            if database:
                search.save_history(
                    database, protocol, read(out / "finalists.json")["result"]["rows"]
                )
            return result


def execute(out, c, train, tune, valid, frames, device):
    from . import distill, neural, training

    p = c["auto"]
    cfg = c["policy"]
    h = content_hash(c)
    limits = cfg["accuracy"]

    def stage(name, fn):
        print("Auto", name, file=sys.stderr, flush=True)
        return science.stage(out / (name + ".json"), h, fn)

    prior = stage(
        "prior",
        lambda: Fits(train, cfg["cutoff"]).fit(
            train,
            dict(
                c["arms"]["wide"],
                stress="stress" in c["arms"],
                dipole="dipole" in c["arms"],
            ),
        ),
    )
    data = [distill.reference(f, prior) for f in train]
    if "curation" in c:
        for row in data:
            row["weight"] = c["curation"]["weights"][row["id"]]
    first = p["seeds"][0]
    grid = c["grid"]

    def fit(key, spec, seed, epochs, extra):
        return training.train(
            out / "checkpoints" / (key + ".pt"),
            spec,
            prior,
            data,
            extra,
            epochs,
            seed,
            device,
            p,
            h,
        )

    def evaluate(name, model, full=False):
        calc = neural.NeuralCalculator(model, device)
        metrics = measure.errors(calc, tune, limits)
        timings = measure.profile(
            calc,
            tune[0].atoms,
            device,
            p["repeats"] if full else 3,
            c["options"]["dt_fs"],
            full,
        )
        if p["native_threads"]:
            from ..runtime.search import native_measurement

            original = timings
            timings = native_measurement(c, model, tune, calc, device, full)
            timings["torch"] = original
            timings["peak_gpu_bytes"] = max(
                original["peak_gpu_bytes"], timings["resident_gpu_bytes"]
            )
        if full and p.get("race"):
            from ..runtime.race import time_model

            race = time_model(out / "race" / name, c, model, train[0].atoms, device)
            timings.update(lammps=race, p95_ms=race["p95_ms"])
        if full and p["efficiency"]:
            timings["torch_stages"] = neural.breakdown(calc, tune[0].atoms)
        memory = sum(
            t.numel() * t.element_size() for t in calc.net.state_dict().values()
        )
        return dict(
            name=name,
            spec=model["spec"],
            ratio=metrics["ratio"],
            metrics=metrics,
            p95_ms=timings["p95_ms"],
            timing=timings,
            peak_gpu_bytes=timings["peak_gpu_bytes"]
            + (memory if device == "cuda" else 0),
            parameter_bytes=memory,
            bytes=len(json.dumps(model, sort_keys=True, indent=2).encode()) + 1,
            model=content_hash(model),
        )

    active = c["recommendation"]["selected"]
    for n, budget in enumerate(p["epochs"]):
        rows = []
        for name in active:

            def trial(name=name, budget=budget):
                model, trace = fit(name, grid[name], first, budget, [])
                return dict(model=model, trace=trace, measurement=evaluate(name, model))

            record = stage(f"round-{n}/{name}", trial)
            rows.append(record["measurement"])
        active = search.promote(rows, p["eta"])
    leaders = sorted(
        active, key=lambda k: next(r["ratio"] for r in rows if r["name"] == k)
    )[:2]
    last = len(p["epochs"]) - 1
    epochs = p["epochs"][-1]
    models = {}

    def train_again(name, spec, seed, extra):
        def run():
            payload, trace = fit(name, spec, seed, epochs, extra)
            return dict(model=payload, trace=trace)

        return stage("trials/" + name, run)["model"]

    for key in leaders:
        models[key] = [read(out / f"round-{last}/{key}.json")["result"]["model"]] + [
            train_again(key + "-" + str(seed), grid[key], seed, [])
            for seed in p["seeds"][1:]
        ]
    teachers = [
        neural.NeuralCalculator(m, device) for key in leaders for m in models[key]
    ]

    native = []
    if p["native_teachers"]:
        from .adapters import native_teacher

        for name in p["native_teachers"]:
            calc, report = native_teacher(out, c, name, train, tune)
            write(out / "native" / name / "comparison.json", report, replace=True)
            native.append(report)
            if report["accepted"]:
                teachers.append(calc)

    def synthetic():
        atoms, labels = distill.generate(train, frames, teachers, prior, p)
        if "curation" in c:
            from ..portfolio.coverage import ascend

            proposal, _ = ascend(train, frames, c["curation"], cfg["cutoff"])
            if proposal is not None:
                atoms.append(proposal)
                labels.append(distill.label(proposal, teachers, train, prior, p))
        if atoms:
            export(out / "proposals.extxyz", atoms)
        return dict(
            labels=labels,
            native=native,
            geometries=[
                dict(
                    symbols=a.get_chemical_symbols(),
                    positions=a.positions.tolist(),
                    cell=a.cell.tolist(),
                    pbc=a.pbc.tolist(),
                    info={k: np.asarray(v).tolist() for k, v in a.info.items()},
                )
                for a in atoms
            ],
            teachers=[content_hash(m) for key in leaders for m in models[key]],
            calls=0,
        )

    generated = stage("distillation", synthetic)
    from ase import Atoms

    extra = distill.pseudo(
        [Atoms(**d) for d in generated["geometries"]], generated["labels"], prior
    )
    student = dict(grid["radial-8"], width=6, radial=5)
    for key, inputs in [("student", []), ("distilled", extra)]:
        if key == "distilled" and not inputs:
            continue
        models[key] = [
            train_again(key + "-" + str(seed), student, seed, inputs)
            for seed in p["seeds"]
        ]
    origin = "distilled" if extra else "student"
    models["compressed"] = [
        neural.payload(neural.restore(m).float()) for m in models[origin]
    ]

    if p["efficiency"]:
        models["pruned"] = [neural.prune(m) for m in models[leaders[0]]]

    def finalists():
        results = []
        for key, variants in models.items():
            row = evaluate(key, variants[0], True)
            replicas = [row["metrics"]] + [
                measure.errors(neural.NeuralCalculator(m, device), tune, limits)
                for m in variants[1:]
            ]
            row["seed_ratios"] = [record["ratio"] for record in replicas]
            row["ratio"] = max(row["seed_ratios"])
            row["rejected"] = reject(row, p)
            if p["efficiency"]:
                row["utility"] = search.utility(row)
            if key in ("compressed", "pruned"):
                source = origin if key == "compressed" else leaders[0]
                original = neural.NeuralCalculator(models[source][0], device)
                compressed = neural.NeuralCalculator(variants[0], device)
                delta = max(
                    float(
                        abs(
                            measure.evaluate(f.atoms, original)[1]
                            - measure.evaluate(f.atoms, compressed)[1]
                        ).max()
                    )
                    for f in tune
                )
                row["max_compression_delta_eV_A"] = delta
                if delta > p["compression_tolerance"]:
                    row["rejected"].append("compression")
            results.append(row)
        return dict(rows=results, **search.pareto(results))

    comparison = stage("finalists", finalists)
    selected = comparison["recommendations"].get(p["objective"])
    # Freeze exactly one first-seed fit. A failed search cannot export its diagnostic fallback.
    diagnostic = selected or min(comparison["rows"], key=lambda r: r["ratio"])["name"]
    model = stage("locked", lambda: models[diagnostic][0])
    calc = neural.NeuralCalculator(model, device)
    stage("validation", lambda: measure.errors(calc, valid, limits))
    stage("physics", lambda: probes.physics(prior, valid, first, calculator=calc))
    stage(
        "application",
        lambda: (
            validate(calc, [f.atoms for f in valid], p["md"]["checks"])
            if p["md"].get("checks")
            else {}
        ),
    )
    for i, (_, _, group) in enumerate(science.grouped.folds(valid)):
        stage(
            f"md-{i}",
            lambda i=i, group=group: probes.run_md(
                prior,
                group[0],
                c["options"],
                p["seeds"][i % len(p["seeds"])],
                calculator=calc,
            ),
        )

    def scale():
        timings = []
        for factor in p["replicas"]:
            a = valid[0].atoms
            if factor != 1:
                if not a.pbc.all():
                    raise ValueError("Scaling requires periodic data")
                a = a.repeat((factor, 1, 1))
            timings.append(
                measure.profile(
                    calc, a, device, p["repeats"], c["options"]["dt_fs"], True
                )
            )
        return timings

    stage("scaling", scale)
    stage(
        "reference",
        lambda: [
            reference_audit(
                dict(
                    energy=f.atoms.get_potential_energy(), forces=f.atoms.get_forces()
                ),
                tolerance_meV_A=limits["force_meV_A"],
            )
            for f in train
        ],
    )
    write(out / "auto.json", decision(out, c, create=True))
    write(out / "CONTENTS.json", inventory(out))
