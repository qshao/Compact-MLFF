"""Study subcommands for libcompactmlff."""

import os
from pathlib import Path

from ..data.split import sha256
from .bridge import build, export_bundle
from .qualification import qualify, verify_runtime


def register(sub):
    b = sub.add_parser("runtime-build", help="Build the C++ inference library")
    b.add_argument("output", type=Path)
    b.add_argument("--cuda", action="store_true")
    b.add_argument("--architecture", type=int)
    b.add_argument("--compiler", type=Path)
    b.add_argument("--lammps-include", type=Path)
    b.add_argument("--lammps-library", type=Path)
    x = sub.add_parser("runtime-export", help="Convert a trusted auto model bundle")
    x.add_argument("bundle", type=Path)
    x.add_argument("output", type=Path)
    for key in ("runtime", "runtime-worker"):
        q = sub.add_parser(
            key, help="Benchmark and check a locked model on native backends"
        )
        for k in ("config", "output"):
            q.add_argument(k, type=Path)
        for k in ("study", "library"):
            q.add_argument("--" + k, type=Path, required=True)
        q.add_argument("--steps", type=int, default=1000)
        q.add_argument("--blocks", type=int, default=5)
        q.add_argument("--repeats", type=int, default=30)
        q.add_argument("--threads", type=int, nargs="+", default=[1, 4])
        q.add_argument("--gpu", type=int, choices=[0, 1])
        q.add_argument("--resume", action="store_true")


def dispatch(args, submit):
    if args.action == "runtime-build":
        dest = build(
            args.output,
            args.cuda,
            args.architecture,
            args.compiler,
            args.lammps_include,
            args.lammps_library,
        )
        report = dict(library=str(dest), sha256=sha256(dest))
        if args.lammps_include:
            plugin = dest.with_name("compactplugin.so")
            report.update(plugin=str(plugin), plugin_sha256=sha256(plugin))
        return report
    if args.action == "runtime-export":
        path = export_bundle(args.bundle, args.output)
        return dict(model=str(path), sha256=sha256(path))
    if args.action == "verify":
        report = verify_runtime(args.directory)
    else:
        if args.action == "runtime" and args.gpu is not None:
            return submit(args)
        if args.action == "runtime-worker" and (
            args.gpu is None or not os.environ.get("INVOCATION_ID")
        ):
            raise ValueError("Use study runtime --gpu")
        report = qualify(
            args.config,
            args.study,
            args.library,
            args.output,
            gpu=args.gpu,
            steps=args.steps,
            blocks=args.blocks,
            repeats=args.repeats,
            threads=args.threads,
            resume=args.resume,
        )
    return dict(
        verified=True,
        status=report["status"],
        selected=report["selected"],
        metrics=report["metrics"],
        steps_per_second=report["timing"][report["selected"]]["steps_per_second"],
        application_validated=False,
    )
