"""End-user study commands, including isolated workstation jobs."""

import os
import subprocess
import sys
import uuid
from pathlib import Path

from ase.io import read as read_atoms

from .examples import initialize
from .inputs import load_inputs
from .storage import read


def register(commands):
    sub = commands.add_parser(
        "study", help="Design, fit and inspect a compact force field"
    ).add_subparsers(dest="action", required=True)
    from ..runtime import cli as runtime_cli

    runtime_cli.register(sub)
    tr = sub.add_parser(
        "transfer", help="Screen state-conditioned fits across stored studies"
    )
    tr.add_argument("config", type=Path)
    tr.add_argument("output", type=Path)
    diag = sub.add_parser(
        "diagnose", help="Replay a monitored LAMMPS campaign without reference labels"
    )
    diag.add_argument("campaign", type=Path)
    diag.add_argument("output", type=Path)
    diag.add_argument("--library", type=Path)
    worker = sub.add_parser(
        "project-worker", help="Internal persistent project service"
    )
    worker.add_argument("config", type=Path)
    worker.add_argument("output", type=Path)
    worker.add_argument("--gpu", type=int, required=True)
    worker.add_argument("--resume", action="store_true")
    for action in ("water-properties", "wham"):
        q = sub.add_parser(action)
        q.add_argument("source", type=Path)
        q.add_argument("output", type=Path)
        if action == "water-properties":
            q.add_argument("--spacing-fs", type=float, required=True)
            q.add_argument("--limits", type=Path)
    q = sub.add_parser(
        "develop", help="Audit stored data and compare reversible dataset edits"
    )
    q.add_argument("config", type=Path)
    q.add_argument("output", type=Path)
    q.add_argument("--budget", type=float, default=0.0)
    q.add_argument("--polar-steps", type=int, default=0)
    q.add_argument("--prior", type=Path)
    for key in ("campaign", "campaign-worker"):
        q = sub.add_parser(key, help="Run a monitored LAMMPS development campaign")
        q.add_argument("config", type=Path)
        q.add_argument("output", type=Path)
        q.add_argument("--gpu", type=int, choices=[0, 1])
        q.add_argument("--resume", action="store_true")
    for key in ("cupotential", "cupotential-worker"):
        q = sub.add_parser(
            key, help="Measure optional NVIDIA OpenMM plugin on water tuning frames"
        )
        for name in ("config", "output"):
            q.add_argument(name, type=Path)
        for name in ("study", "python"):
            q.add_argument("--" + name, type=Path, required=True)
        q.add_argument("--replicate", type=int, default=1, choices=[1, 2, 3, 4])
        q.add_argument("--gpu", type=int, choices=[0, 1], required=True)
        q.add_argument("--resume", action="store_true")
    sub.add_parser(
        "plugins", help="List installed scoring policies without loading them"
    )
    ui = sub.add_parser(
        "editor", help="Create a local settings editor from a study YAML"
    )
    ui.add_argument("config", type=Path)
    ui.add_argument("output", type=Path)
    qualify = sub.add_parser(
        "qualify", help="Check a frozen neural campaign and independent evidence"
    )
    for key in ("study", "confirmation", "output"):
        qualify.add_argument(key, type=Path)
    timing = sub.add_parser(
        "retime", help="Repeat finalist measurements on CPU without reselection"
    )
    for key in ("config", "study", "output"):
        timing.add_argument(key, type=Path)
    timing.add_argument("--blocks", type=int, default=6)
    timing.add_argument("--repeats", type=int, default=50)
    timing.add_argument("--resume", action="store_true")
    for action in ("auto", "auto-worker"):
        auto = sub.add_parser(
            action, help="Search, distill and qualify compact neural models"
        )
        auto.add_argument("config", type=Path)
        auto.add_argument("output", type=Path)
        auto.add_argument("--policy", type=Path)
        auto.add_argument("--gpu", type=int, choices=[0, 1])
        auto.add_argument("--database", type=Path)
        auto.add_argument("--resume", action="store_true")
    science = sub.add_parser(
        "science", help="Run grouped development qualification on stored data"
    )
    science.add_argument("config", type=Path)
    science.add_argument("output", type=Path)
    science.add_argument("--policy", type=Path)
    science.add_argument("--resume", action="store_true")
    revision = sub.add_parser(
        "revise",
        help="Compare uncertainty, dataset and model revisions on stored labels",
    )
    revision.add_argument("config", type=Path)
    revision.add_argument("output", type=Path)
    revision.add_argument("--seeds", type=int, nargs="+", default=[17, 41, 73])
    revision.add_argument("--calibration-groups", type=int, default=0)
    revision.add_argument("--audit-slots", type=int, default=0)
    revision.add_argument("--attempts", type=int, default=0)
    revision.add_argument("--keep", type=int, default=4)
    revision.add_argument("--resume", action="store_true")
    bench = sub.add_parser(
        "benchmark", help="Compare four acquisition policies on stored labels"
    )
    bench.add_argument("config", type=Path)
    bench.add_argument("output", type=Path)
    bench.add_argument("--seeds", type=int, nargs="+", default=[17, 41, 73])
    confirm = sub.add_parser(
        "confirm", help="Check a frozen development winner on independent labels"
    )
    for item in ("config", "study", "external", "output"):
        confirm.add_argument(item, type=Path)
    confirm.add_argument("--gpu", type=int, choices=[0, 1])
    init = sub.add_parser("init", help="Create an editable example")
    init.add_argument("directory", type=Path)
    init.add_argument(
        "--example",
        choices=["demo", "molecule", "geometry", "adaptive", "mixture"],
        default="demo",
    )
    gen = sub.add_parser(
        "generate", help="Create a geometry-only shortlist from pool seeds"
    )
    gen.add_argument("config", type=Path)
    gen.add_argument("output", type=Path)
    for name in ("plan", "run", "submit", "worker"):
        cmd = sub.add_parser(name)
        cmd.add_argument("config", type=Path)
        if name != "plan":
            cmd.add_argument("output", type=Path)
            cmd.add_argument("--resume", action="store_true")
        if name in ("submit", "worker"):
            cmd.add_argument("--gpu", type=int, choices=[0, 1], required=True)
    for name in ("verify", "status"):
        sub.add_parser(name).add_argument("directory", type=Path)
    pred = sub.add_parser("predict")
    pred.add_argument("bundle", type=Path)
    pred.add_argument("geometry", type=Path)
    pred.add_argument("--gpu", type=int, choices=[0, 1])


def submit(args):
    from compact_mlff.project import project_root
    from compact_mlff.resources import gpu_inventory

    root = project_root()
    if args.action == "project":
        from ..portfolio.workflow import recipe

        cfg, _, plan = load_inputs(recipe(args.config)["study"], check_engines=False)
    elif args.action == "campaign":
        from ..runtime.campaign import config

        cfg, _, plan = load_inputs(config(args.config)["study"], check_engines=False)
    else:
        cfg, _, plan = load_inputs(args.config)
    if (
        args.action not in ("auto", "runtime", "cupotential", "campaign", "project")
        and not plan["gpu"]
    ):
        raise ValueError("Use study run for a CPU study")
    if args.gpu not in {r["index"] for r in gpu_inventory()}:
        raise ValueError("GPU unavailable")
    busy = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    )
    if busy.strip():
        raise ValueError("GPU in use")
    out = args.output.resolve()
    if out.exists() != args.resume:
        raise ValueError("Use a fresh directory, or --resume for an interrupted run")
    name = "compact-study-" + uuid.uuid4().hex[:12]
    log = out.parent / (name + ".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "systemd-run",
        "--user",
        "--unit=" + name,
        "--property=Type=exec",
        "--property=RemainAfterExit=yes",
        "--property=RuntimeMaxSec=infinity",
        "--property=Restart=no",
        "--property=StandardError=inherit",
        "--property=StandardOutput=append:" + str(log),
        "--working-directory=" + str(root),
        "--setenv=PYTHONPATH=" + str(Path(__file__).resolve().parents[2]),
        "--setenv=COMPACT_MLFF_ROOT=" + str(root),
        "--setenv=CUDA_VISIBLE_DEVICES=" + str(args.gpu),
        "--setenv=OMP_NUM_THREADS=2",
        "--setenv=OPENBLAS_NUM_THREADS=1",
        sys.executable,
        "-u",
        "-m",
        "compact_mlff.cli",
        "study",
        args.action + "-worker"
        if args.action in ("auto", "runtime", "cupotential", "campaign", "project")
        else "worker",
        str(args.config.resolve()),
        str(out),
        "--gpu",
        str(args.gpu),
    ]
    if args.action == "auto":
        if args.policy and read(args.policy).get("native_threads"):
            from ..runtime.search import library

            cmd.insert(
                cmd.index(sys.executable), "--setenv=CMLFF_LIBRARY=" + str(library())
            )
        for key in ("policy", "database"):
            value = getattr(args, key)
            if value is not None:
                cmd.extend(["--" + key, str(value.resolve())])
    if args.action == "cupotential":
        cmd.extend(
            [
                "--study",
                str(args.study.resolve()),
                "--python",
                str(args.python.absolute()),
                "--replicate",
                str(args.replicate),
            ]
        )
    if args.action == "runtime":
        cmd.extend(
            [
                "--study",
                str(args.study.resolve()),
                "--library",
                str(args.library.resolve()),
                "--steps",
                str(args.steps),
                "--blocks",
                str(args.blocks),
                "--repeats",
                str(args.repeats),
                "--threads",
                *map(str, args.threads),
            ]
        )
    if args.resume:
        cmd.append("--resume")
    subprocess.run(cmd, check=True)
    receipt = subprocess.check_output(
        [
            "systemctl",
            "--user",
            "show",
            name,
            "-p",
            "SubState",
            "-p",
            "MainPID",
            "-p",
            "ExecStart",
        ],
        text=True,
    )
    log.with_suffix(".submission").write_text(receipt)
    return dict(service=name, log=str(log), output=str(out), scope=cfg["scope"])


def dispatch(args):
    if args.action == "transfer":
        from ..science.transfer import run

        return run(args.config, args.output)
    if args.action == "verify" and (args.directory / "transfer.json").exists():
        from ..science.transfer import verify as verify_transfer

        return verify_transfer(args.directory)
    if args.action == "verify" and (args.directory / "diagnosis.json").exists():
        from ..runtime.guard import verify as verify_diagnosis

        return verify_diagnosis(args.directory)
    if args.action == "diagnose":
        from ..runtime.guard import diagnose

        return diagnose(args.campaign, args.output, args.library)
    if args.action == "project-worker":
        from ..portfolio.workflow import recipe, run

        p = recipe(args.config)
        if (
            not os.environ.get("INVOCATION_ID")
            or args.gpu != p.get("gpu")
            or args.output.resolve() != Path(p["output"])
        ):
            raise ValueError("Submit using compact-mlff run")
        return run(args.config, args.resume)
    if args.action == "verify" and (args.directory / "project.json").is_file():
        from ..portfolio.workflow import verify

        return verify(args.directory)
    if args.action in ("water-properties", "wham"):
        from ..science.sampling import water, wham
        from .storage import write

        if args.action == "wham":
            result = wham(**read(args.source))
        else:
            result = water(
                read_atoms(args.source, index=":"),
                args.spacing_fs,
                read(args.limits) if args.limits else None,
            )
        write(args.output, result)
        return result
    if args.action == "develop":
        from ..science.develop import run

        return run(args.config, args.output, args.budget, args.polar_steps, args.prior)
    if args.action == "verify" and (args.directory / "development.json").exists():
        from ..science.develop import audit

        return audit(args.directory)
    if args.action in ("campaign", "campaign-worker"):
        from ..runtime.campaign import run

        if args.action == "campaign" and args.gpu is not None:
            return submit(args)
        if args.action == "campaign-worker" and (
            not os.environ.get("INVOCATION_ID") or args.gpu is None
        ):
            raise ValueError("Submit using study campaign --gpu")
        return run(args.config, args.output, args.gpu, args.resume)
    if args.action == "verify" and (args.directory / "campaign.json").exists():
        from ..runtime.campaign import audit

        return audit(args.directory)
    if args.action == "cupotential":
        return submit(args)
    if args.action == "cupotential-worker":
        if not os.environ.get("INVOCATION_ID"):
            raise ValueError("Submit using study cupotential")
        from ..physics.cupotential import benchmark

        return benchmark(
            args.config,
            args.study,
            args.output,
            args.python,
            gpu=args.gpu,
            replicate=args.replicate,
            resume=args.resume,
        )
    if args.action == "verify" and (args.directory / "cupotential.json").exists():
        from ..physics.cupotential import verify

        return verify(args.directory)
    if args.action.startswith("runtime") or (
        args.action == "verify" and (args.directory / "runtime.json").is_file()
    ):
        from ..runtime import cli as runtime_cli

        return runtime_cli.dispatch(args, submit)
    if args.action == "qualify":
        from ..auto.qualification import qualify

        return qualify(args.study, args.confirmation, args.output)
    if args.action == "retime":
        from ..auto.retime import retime

        return retime(
            args.config,
            args.study,
            args.output,
            blocks=args.blocks,
            repeats=args.repeats,
            resume=args.resume,
        )
    if args.action == "verify" and (args.directory / "timing-results.json").exists():
        from ..auto.retime import verify_timing

        return verify_timing(args.directory)
    if args.action in ("auto", "auto-worker"):
        from ..auto.workflow import automate, settings

        policy = read(args.policy) if args.policy else {}
        settings(policy)
        if args.action == "auto" and args.gpu is not None:
            return submit(args)
        if args.action == "auto-worker" and (
            args.gpu is None or not os.environ.get("INVOCATION_ID")
        ):
            raise ValueError("Use study auto --gpu for persistent services")
        return automate(
            args.config,
            args.output,
            policy,
            gpu=args.gpu,
            resume=args.resume,
            database=args.database,
        )
    if args.action in ("verify", "status") and (args.directory / "auto.json").exists():
        from ..auto.workflow import verify_auto

        return verify_auto(args.directory)
    if args.action == "science":
        from ..science.workflow import campaign

        return campaign(
            args.config,
            args.output,
            resume=args.resume,
            **(read(args.policy) if args.policy else {}),
        )
    if args.action == "verify" and (args.directory / "science.json").exists():
        from ..science.workflow import verify_campaign

        return verify_campaign(args.directory)
    if args.action == "plugins":
        from compact_mlff.plugins import discover

        return discover()
    if args.action == "init" and args.example == "mixture":
        from .interface import mixture

        return mixture(args.directory)
    if args.action == "editor":
        from .interface import editor

        return editor(args.config, args.output)
    if args.action == "init" and args.example == "adaptive":
        from .interface import adaptive

        return adaptive(args.directory)
    if args.action == "revise":
        from ..uncertainty.replay import revise

        return revise(
            args.config,
            args.output,
            seeds=args.seeds,
            calibration_groups=args.calibration_groups,
            audit_slots=args.audit_slots,
            attempts=args.attempts,
            keep=args.keep,
            resume=args.resume,
        )
    if args.action == "benchmark":
        from .evidence import benchmark

        return benchmark(args.config, args.output, args.seeds)
    if args.action == "confirm":
        from .evidence import confirm

        return confirm(args.config, args.study, args.external, args.output, args.gpu)
    if args.action == "generate":
        from .generation import generate

        return generate(args.config, args.output)
    if args.action == "init" and args.example == "geometry":
        from .generation import example

        return example(args.directory)
    from .run import run

    if args.action == "init":
        return initialize(args.directory, args.example)
    if args.action == "plan":
        cfg, _, plan = load_inputs(args.config)
        return dict(
            plan,
            plugins=cfg.get("plugins", {}),
            methods=list(cfg["methods"]),
            models=list(cfg["models"]),
            budget=cfg["budget"],
        )
    if args.action == "submit":
        return submit(args)
    if args.action in ("run", "worker"):
        if args.action == "worker" and not os.environ.get("INVOCATION_ID"):
            raise ValueError("Use study submit for persistent GPU work")
        return run(
            args.config, args.output.resolve(), getattr(args, "gpu", None), args.resume
        )
    if args.action == "status":
        p = args.directory
        if (p / "auto.lock").exists():
            return dict(
                completed=False,
                round_trials=len(list(p.glob("round-*/*.json"))),
                checkpoints=len(list(p.glob("checkpoints/*.pt"))),
            )
        if (p / "protocol.json").exists() and "arms" in read(p / "protocol.json"):
            if (p / "science.json").exists() and (p / "CONTENTS.json").exists():
                from ..science.workflow import verify_campaign

                report = verify_campaign(p)
                return dict(
                    completed=True,
                    labels=report["stored_calls"],
                    selection=report["status"],
                )
            return dict(
                completed=False, stages=sorted(q.stem for q in p.glob("*.json"))
            )
        if not p.is_dir():
            raise ValueError("No study directory")
        return dict(
            completed=(p / "CONTENTS.json").exists(),
            labels=len(list(p.glob("labels/*/*/verified.json"))),
            iterations=len(list(p.glob("iteration-*/choice.json"))),
            selection=read(p / "report.json")["status"]
            if (p / "report.json").exists()
            else None,
        )
    if args.action == "verify" and (args.directory / "revision.json").is_file():
        from ..uncertainty.report import verify_revision

        return verify_revision(args.directory)
    if args.action == "verify":
        if (args.directory / "benchmark.json").exists() or (
            args.directory / "comparison.json"
        ).exists():
            from .evidence import verify

            return verify(args.directory)
        if (args.directory / "generation.json").is_file():
            from .generation import verify_generation

            return verify_generation(args.directory)
        from .report import audit

        return audit(args.directory)
    from .deploy import open_model

    atoms = read_atoms(args.geometry, index=":")
    if len(atoms) != 1:
        raise ValueError("Supply a single geometry")
    a = atoms[0]
    with open_model(args.bundle, args.gpu) as calc:
        a.calc = calc
        return dict(
            scope=calc.passport["scope"],
            energy_eV=a.get_potential_energy(),
            forces_eV_A=a.get_forces().tolist(),
        )
