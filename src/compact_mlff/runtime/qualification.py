"""Frozen-model native qualification. Tune execution only on development pool frames."""

import platform
from pathlib import Path
import numpy as np
from ..study.storage import read, write, inventory
from ..study.inputs import load_inputs
from ..auto.workflow import verify_auto
from ..auto.measure import errors, profile
from ..science.workflow import stage
from ..science.probes import physics, run_md
from ..physics.base import content_hash
from ..data.split import sha256
from .bridge import Native, export_bundle


def prediction(calc, a):
    b = a.copy()
    b.calc = calc
    return (
        b.get_potential_energy() / len(b),
        b.get_forces(),
        b.get_stress() if b.pbc.all() else 0.0,
    )


def compare(calc, frames, reference, tol):
    maxima = np.zeros(3)
    for f, ref in zip(frames, reference, strict=True):
        values = prediction(calc, f.atoms)
        maxima = np.maximum(
            maxima, [np.max(np.abs(x - y)) for x, y in zip(values, ref, strict=True)]
        )
    return dict(
        maxima=maxima.tolist(),
        limits=tol,
        units=["eV/atom", "eV/A", "eV/A^3"],
        passed=bool(np.all(maxima <= tol)),
    )


def tournament(factory, keys, a, dt, repeats, blocks, measure):
    """Use paired shuffled blocks so the initial order cannot decide the winner."""
    if blocks < 3 or repeats < 3:
        raise ValueError("Require three or more blocks and repeats")
    rows = {key: [] for key in keys}
    for n in range(blocks):
        order = list(keys)
        np.random.default_rng(404 + n).shuffle(order)
        for key in order:

            def run(key=key):
                with factory(key) as calc:
                    # Both calculators copy results to host synchronously.
                    result = profile(calc, a, "cpu", repeats, dt, True)
                    result.pop("peak_gpu_bytes")
                    if isinstance(calc, Native):
                        result["resident_gpu_bytes"] = calc.device_bytes()
                    return result

            rows[key].append(measure(f"time-{n}-{key}", run))
    return {
        key: dict(
            blocks=data,
            **{
                metric: float(np.median([r[metric] for r in data]))
                for metric in ("p95_ms", "steps_per_second", "ns_day")
            },
        )
        for key, data in rows.items()
    }


def qualify(
    config,
    run,
    library,
    out,
    *,
    gpu=None,
    threads=(1, 4),
    steps=1000,
    blocks=5,
    repeats=30,
    resume=False,
):
    from ..study.bundle import device
    from ..auto.neural import NeuralCalculator
    from contextlib import nullcontext
    from ..science.grouped import folds
    import torch, ase, fcntl

    run, library, out = map(Path, (run, library, out))
    if (
        not threads
        or len(set(threads)) != len(threads)
        or any(type(t) != int or not 1 <= t <= 256 for t in threads)
        or steps < 10
        or out.resolve().is_relative_to(run.resolve())
    ):
        raise ValueError("Invalid measurement settings")
    selection = verify_auto(run)
    if not selection["winner"]:
        raise ValueError("No eligible locked model")
    cfg, frames, plan = load_inputs(Path(config), check_engines=False)
    c = read(run / "protocol.json")
    if cfg != c["policy"] or plan["files"] != c["inputs"]:
        raise ValueError("Input mismatch")
    mapping = {f.id: f for f in frames}
    tune = [mapping[i] for i in c["tune"]]
    valid = [mapping[i] for i in c["valid"]]
    if resume and not (out / "protocol.json").exists():
        raise ValueError("Original run required")
    out.mkdir(parents=True, exist_ok=resume)
    model = read(run / "model/potential.json")
    with device(gpu), (out / "runtime.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        options = dict(c["options"], steps=steps)
        settings = dict(
            study=sha256(run / "CONTENTS.json"),
            library=sha256(library),
            policy=options,
            threads=list(threads),
            gpu=gpu,
            blocks=blocks,
            repeats=repeats,
            torch=str(torch.__version__),
            ase=ase.__version__,
            python=platform.python_version(),
            numpy=np.__version__,
            hardware=platform.machine()
            if gpu is None
            else torch.cuda.get_device_name(),
            source={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
            tune=c["tune"],
            valid=c["valid"],
            winner=selection["winner"],
        )
        write(out / "protocol.json", settings)
        if (out / "CONTENTS.json").exists():
            return verify_runtime(out)
        path = out / "model.cmlff"
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            expected = export_bundle(run / "model", Path(temp) / "expected.cmlff")
            if path.exists():
                if sha256(path) != sha256(expected):
                    raise ValueError("Changed native model")
            else:
                export_bundle(run / "model", path)

        def record(name, callback):
            print(name, flush=True)
            return stage(out / (name + ".json"), content_hash(settings), callback)

        def factory(key):
            engine, mode = key.split("-")
            if engine == "torch":
                return nullcontext(NeuralCalculator(model, mode))
            return Native(
                path,
                library,
                threads=1 if engine == "cuda" else int(engine),
                backend="cuda" if engine == "cuda" else "cpu",
                mode=mode,
            )

        engines = list(map(str, threads)) + (["cuda"] if gpu is not None else [])
        reference = NeuralCalculator(model)
        target = [prediction(reference, f.atoms) for f in tune]
        passed = []
        for engine in engines:
            for mode in ("double", "mixed", "int8"):
                key = engine + "-" + mode

                def screen(key=key, mode=mode):
                    with factory(key) as calc:
                        limits = (
                            [1e-9, 1e-8, 1e-9]
                            if mode == "double" and model["precision"] == "float64"
                            else [1e-5, 1e-4, 1e-5]
                        )
                        result = compare(calc, tune, target, limits)
                        if result["passed"]:
                            calc.single_precision = mode == "mixed"
                            result["physics"] = physics(
                                model["prior"], tune[:1], 17, calculator=calc
                            )
                            result["passed"] = result["physics"]["passed"]
                        return result

                if record("screen-" + key, screen)["passed"]:
                    passed.append(key)
        if not passed:
            raise ValueError("All precision modes failed")
        keys = passed + ["torch-cpu"] + (["torch-cuda"] if gpu is not None else [])
        timing = tournament(
            factory, keys, tune[0].atoms, options["dt_fs"], repeats, blocks, record
        )

        def lock_choice():
            safe = [
                k
                for k in passed
                if all(
                    r["md_delta_meV_atom"] <= options["max_drift_meV_atom"]
                    for r in timing[k]["blocks"]
                )
            ]
            if not safe:
                raise ValueError("No stable runtime")
            return dict(
                key=max(safe, key=lambda k: timing[k]["steps_per_second"]),
                timing=timing,
            )

        choice = record("locked", lock_choice)
        with factory(choice["key"]) as calc:
            calc.single_precision = choice["key"].endswith("mixed")
            limits = read(out / ("screen-" + choice["key"] + ".json"))["result"][
                "limits"
            ]
            parity = record(
                "parity",
                lambda: compare(
                    calc, valid, [prediction(reference, f.atoms) for f in valid], limits
                ),
            )
            metrics = record("metrics", lambda: errors(calc, valid, cfg["accuracy"]))
            physical = record(
                "physics", lambda: physics(model["prior"], valid, 17, calculator=calc)
            )
            dynamics = []
            if parity["passed"] and physical["passed"] and metrics["ratio"] <= 1:
                for n, (_, _, group) in enumerate(folds(valid)):
                    dynamics.append(
                        record(
                            "md-" + str(n),
                            lambda group=group, n=n: run_md(
                                model["prior"],
                                group[0],
                                options,
                                options["seeds"][n % len(options["seeds"])],
                                calculator=calc,
                            ),
                        )
                    )
        passed_gate = bool(dynamics) and all(r["passed"] for r in dynamics)
        result = dict(
            status="PASS" if passed_gate else "FAIL",
            scope="numerical_development",
            application_validated=False,
            selected=choice["key"],
            model=sha256(path),
            timing=timing,
            parity=parity,
            metrics=metrics["systems"],
            drift=[r["drift"] for r in dynamics],
        )
        write(out / "runtime.json", result)
        write(out / "CONTENTS.json", inventory(out))
        return verify_runtime(out)


def verify_runtime(out):
    out = Path(out)
    if inventory(out) != read(out / "CONTENTS.json"):
        raise ValueError("Changed runtime evidence")
    result = read(out / "runtime.json")
    config = read(out / "protocol.json")
    contract = content_hash(config)

    def receipt(name):
        record = read(out / (name + ".json"))
        if record["contract"] != contract or record["digest"] != content_hash(
            record["result"]
        ):
            raise ValueError("Mismatched runtime receipt")
        return record["result"]

    locked = receipt("locked")
    selected = locked["key"]
    metrics = receipt("metrics")
    parity = receipt("parity")
    passed = parity["passed"] and metrics["ratio"] <= 1 and receipt("physics")["passed"]
    trajectories = [
        receipt("md-" + str(i)) for i in range(len(list(out.glob("md-*.json"))))
    ]
    timing = locked["timing"]
    for key, row in timing.items():
        data = [receipt(f"time-{n}-{key}") for n in range(config["blocks"])]
        if data != row["blocks"] or any(
            row[k] != float(np.median([r[k] for r in data]))
            for k in ("p95_ms", "steps_per_second", "ns_day")
        ):
            raise ValueError("Timing mismatch")
    eligible = [
        key
        for key, row in timing.items()
        if not key.startswith("torch-")
        and receipt("screen-" + key)["passed"]
        and all(
            b["md_delta_meV_atom"] <= config["policy"]["max_drift_meV_atom"]
            for b in row["blocks"]
        )
    ]
    if (
        not eligible
        or selected not in eligible
        or timing[selected]["steps_per_second"]
        != max(timing[k]["steps_per_second"] for k in eligible)
    ):
        raise ValueError("Incorrect runtime selection")
    passed = passed and bool(trajectories) and all(t["passed"] for t in trajectories)
    expected = dict(
        status="PASS" if passed else "FAIL",
        scope="numerical_development",
        application_validated=False,
        selected=selected,
        model=sha256(out / "model.cmlff"),
        timing=timing,
        parity=parity,
        metrics=metrics["systems"],
        drift=[t["drift"] for t in trajectories],
    )
    if result != expected:
        raise ValueError("Inconsistent runtime summary")
    return result
