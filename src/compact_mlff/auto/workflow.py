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
from ..study.storage import inventory, read, verify, write
from ..uncertainty.revision import reference_audit
from . import measure, search


def settings(options):
    p = dict(
        seeds=[17, 41],
        curation=None,
        race=None,
        retries=1,
        physical_penalty=0.0,
        epochs=[2, 5, 12],
        eta=2,
        candidates=6,
        grid={},
        efficiency=False,
        native_teachers=[],
        native_threads=0,
        qualification={},
        max_parameters=1000000,
        checkpoint=4,
        repeats=15,
        attempts=6,
        teacher_weight=0.3,
        spread_limit=0.15,
        distance_limit=0.75,
        energy_scale=0.005,
        force_scale=0.3,
        stress_scale=0.01,
        max_bytes=10000000,
        max_ms=1000.0,
        max_gpu_bytes=4000000000,
        objective="fastest",
        replicas=[1],
        md={},
        compression_tolerance=0.005,
    )
    if not isinstance(options, dict) or set(options) - set(p):
        raise ValueError("Unsupported neural search policy")
    p.update(options)
    if (
        p["objective"]
        not in ("fastest", "smallest", "accurate", "balanced", "memory", "utility")
        or type(p["efficiency"]) != bool
        or (p["objective"] == "utility" and not p["efficiency"])
        or not isinstance(p["grid"], dict)
        or not isinstance(p["md"], dict)
        or {"seeds", "attempts"} & set(p["md"])
    ):
        raise ValueError("Invalid search settings")
    for key in ("epochs", "seeds", "replicas"):
        xs = p[key]
        if (
            not isinstance(xs, list)
            or len(xs) != len(set(xs))
            or not xs
            or any(type(x) != int or x <= 0 for x in xs)
        ):
            raise ValueError("Use unique positive integer lists")
    if (
        len(p["seeds"]) < 2
        or len(p["epochs"]) < 2
        or sorted(p["epochs"]) != p["epochs"]
        or p["replicas"][0] != 1
    ):
        raise ValueError("Require two seeds, increasing rungs and original size")
    for key in (
        "eta",
        "candidates",
        "checkpoint",
        "repeats",
        "attempts",
        "max_bytes",
        "max_gpu_bytes",
    ):
        if type(p[key]) != int or p[key] < 1:
            raise ValueError("Invalid integer limit")
    if (
        p["eta"] < 2
        or p["candidates"] < (4 if p["efficiency"] else 3)
        or p["repeats"] < 3
        or p["teacher_weight"] > 1
    ):
        raise ValueError(
            "Require multiple families, repetitions and bounded teacher influence"
        )
    for key in (
        "max_ms",
        "spread_limit",
        "distance_limit",
        "energy_scale",
        "force_scale",
        "stress_scale",
        "teacher_weight",
        "compression_tolerance",
    ):
        if type(p[key]) not in (int, float) or not 0 < p[key] < np.inf:
            raise ValueError("Use positive finite thresholds")
    if not isinstance(p["native_teachers"], list) or len(
        set(p["native_teachers"])
    ) != len(p["native_teachers"]):
        raise ValueError("Specify unique native teacher names")
    if (
        type(p["retries"]) != int
        or not 0 <= p["retries"] <= 3
        or type(p["physical_penalty"]) not in (int, float)
        or not 0 <= p["physical_penalty"] < np.inf
    ):
        raise ValueError("Invalid retry budget or physical penalty")
    if p["curation"] is not None:
        from ..portfolio.coverage import options as curate

        p["curation"] = curate(p["curation"])
    q = p["qualification"]
    if not isinstance(q, dict) or (
        q
        and (
            not isinstance(q, dict)
            or set(q) != {"min_groups", "min_md_fs", "require_checks"}
            or type(q["min_groups"]) != int
            or q["min_groups"] < 1
            or type(q["min_md_fs"]) not in (int, float)
            or not 0 < q["min_md_fs"] < np.inf
            or not isinstance(q["require_checks"], list)
            or not q["require_checks"]
            or not all(isinstance(k, str) for k in q["require_checks"])
        )
    ):
        raise ValueError(
            "Predeclare qualification groups, MD duration and application checks"
        )
    if type(p["native_threads"]) != int or not 0 <= p["native_threads"] <= 256:
        raise ValueError("Invalid native thread count")
    if type(p["max_parameters"]) != int or p["max_parameters"] < 1:
        raise ValueError("Specify a parameter limit")
    return p


def split(pool, seed):
    groups = sorted({f.parent for f in pool})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    hold = set(groups[: max(1, len(groups) // 4)])
    return [f for f in pool if f.parent not in hold], [
        f for f in pool if f.parent in hold
    ]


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


def reject(row, p):
    failed = []
    if (
        p.get("race")
        and row["timing"]["lammps"]["drift_meV_atom"] > p["race"]["drift_meV_atom"]
    ):
        failed.append("LAMMPS drift")
    if row["ratio"] > 1:
        failed.append("tuning")
    if p.get("native_threads") and (
        not row["timing"]["parity"]["passed"]
        or row["timing"]["native_bytes"] > p["max_bytes"]
    ):
        failed.append("native")
    if row["p95_ms"] > p["max_ms"]:
        failed.append("latency")
    if row["bytes"] > p["max_bytes"]:
        failed.append("size")
    if row["peak_gpu_bytes"] > p["max_gpu_bytes"]:
        failed.append("memory")
    return failed


def decision(out, c, *, create=False):
    p = c["auto"]
    digest = content_hash(c)

    def fetch(name):
        d = read(out / (name + ".json"))
        if d["contract"] != digest or content_hash(d["result"]) != d["digest"]:
            raise ValueError("Trial binding mismatch")
        return d["result"]

    roles = c["roles"]
    sets = [{roles[k] for k in c[key]} for key in ("train", "tune", "valid")]
    original = set(c["pool"]) - set(c["tune"])
    if "curation" in c:
        record = c["curation"]
        if (
            set(record["weights"]) != original
            or record["retained"] != c["train"]
            or record["after"] > record["before"] * (1 + record["tolerance"]) + 1e-10
        ):
            raise ValueError("Invalid training reduction")
    elif set(c["train"]) != original:
        raise ValueError("Invalid neural data split")
    if len(set.union(*sets)) != sum(map(len, sets)) or not set(
        c["train"] + c["tune"]
    ) <= set(c["pool"]):
        raise ValueError("Invalid neural data split")
    active = c["recommendation"]["selected"]
    for n, budget in enumerate(p["epochs"]):
        records = [fetch(f"round-{n}/{name}") for name in active]
        if any(
            len(r["trace"]) != budget
            or r["measurement"]["model"] != content_hash(r["model"])
            for r in records
        ):
            raise ValueError("Incomplete training trial")
        active = search.promote([r["measurement"] for r in records], p["eta"])
    comp = fetch("finalists")
    rows = comp["rows"]
    synthetic = fetch("distillation")
    expected = set(
        sorted(
            active,
            key=lambda k: next(
                r["measurement"]["ratio"]
                for r in records
                if r["measurement"]["name"] == k
            ),
        )[:2]
    ) | {"compressed", "student"}
    if p.get("efficiency"):
        expected.add("pruned")
    if any(label["accepted"] for label in synthetic["labels"]):
        expected.add("distilled")
    if (
        len(rows) != len(expected)
        or {r["name"] for r in rows} != expected
        or len(synthetic["labels"]) != len(synthetic["geometries"])
    ):
        raise ValueError("Incomplete finalist or teacher records")
    for row in rows:
        if (
            len(row["seed_ratios"]) != len(p["seeds"])
            or row["seed_ratios"][0] != row["metrics"]["ratio"]
        ):
            raise ValueError("Incomplete seed measurements")
        if p.get("efficiency") and (
            row.get("utility") != search.utility(row)
            or (
                row["name"] in ("pruned", "compressed")
                and "max_compression_delta_eV_A" not in row
            )
        ):
            raise ValueError("Inconsistent efficiency decision")
        rejected = reject(row, p)
        if row.get("max_compression_delta_eV_A", 0) > p["compression_tolerance"]:
            rejected.append("compression")
        if (
            rejected != row["rejected"]
            or row["ratio"] != max(row["seed_ratios"])
            or [f["id"] for f in row["metrics"]["rows"]] != c["tune"]
        ):
            raise ValueError("Invalid candidate eligibility")
    frontier = search.pareto(rows)
    if any(comp[k] != v for k, v in frontier.items()):
        raise ValueError("Inconsistent Pareto set")
    selected = frontier["recommendations"].get(p["objective"])
    key = selected or min(rows, key=lambda r: r["ratio"])["name"]
    model = fetch("locked")
    record = next(r for r in rows if r["name"] == key)
    if content_hash(model) != record["model"] or model["prior"] != fetch("prior"):
        raise ValueError("Changed frozen model")
    validation = fetch("validation")
    if [r["id"] for r in validation["rows"]] != c["valid"] or any(
        validation[k] != v
        for k, v in science.grouped.metrics(
            validation["rows"], c["policy"]["accuracy"]
        ).items()
    ):
        raise ValueError("Invalid validation metrics")
    labels = fetch("distillation")["labels"]
    if any(
        r["role"] != "teacher"
        or r["parent"] not in c["train"]
        or r["accepted"]
        != (
            r["spread_eV_A"] <= p["spread_limit"]
            and r["novelty"] <= p["distance_limit"]
        )
        for r in labels
    ):
        raise ValueError("Unsound teacher attribution")
    failed = []
    if not selected:
        failed.append("search")
    if validation["ratio"] > 1:
        failed.append("validation")
    if not fetch("physics")["passed"]:
        failed.append("physics")
    if any(r["reference_issue"] for r in fetch("reference")):
        failed.append("reference")
    if any(not row["passed"] for row in fetch("application").values()):
        failed.append("application")
    if any(not fetch(f"md-{i}")["passed"] for i in range(len(sets[-1]))):
        failed.append("dynamics")
    scaling = fetch("scaling")
    if any(
        r["p95_ms"] > p["max_ms"]
        or r["peak_gpu_bytes"]
        + (record["parameter_bytes"] if c["hardware"].startswith("cuda") else 0)
        > p["max_gpu_bytes"]
        or r["md_delta_meV_atom"] > c["options"]["max_drift_meV_atom"]
        for r in scaling
    ):
        failed.append("scaling")
    winner = None
    folder = out / "model"
    if not failed:
        path = folder / "potential.json"
        if create:
            write(path, model)
        if read(path) != model or path.stat().st_size != record["bytes"]:
            raise ValueError("Export mismatch")
        meta = dict(
            family="auto",
            file=path.name,
            sha256=sha256(path),
            bytes=path.stat().st_size,
        )
        from ..science.bundle import passport

        expected = passport(out, c, key, meta, c["train"])
        if create:
            write(folder / "passport.json", expected)
            write(folder / "CONTENTS.json", inventory(folder))
        if verify(folder) != expected:
            raise ValueError("Invalid neural passport")
        winner = expected["winner"]
    elif folder.exists():
        raise ValueError("Ineligible export")
    return dict(
        scope="development",
        status="NO_MATCH" if failed else "DEVELOPMENT_MATCH",
        failed=failed,
        application_validated=False,
        protocol=digest,
        selected=selected,
        evaluated=key,
        winner=winner,
        stored_calls=c["stored_calls"],
        live_calls=0,
        accepted_teacher_labels=sum(r["accepted"] for r in labels),
        metrics=validation["systems"],
        **frontier,
    )


def verify_auto(out):
    out = Path(out)
    if any(x.is_symlink() for x in out.rglob("*")) or inventory(out) != read(
        out / "CONTENTS.json"
    ):
        raise ValueError("Changed neural campaign")
    c = read(out / "protocol.json")
    result = decision(out, c)
    if result != read(out / "auto.json"):
        raise ValueError("Changed neural decision")
    return dict(verified=True, **result)
