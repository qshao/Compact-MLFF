"""Portable development workflow commands."""

from pathlib import Path
from ase.io import read as read_atoms
from ..study.storage import read
from . import adapters, registry
from .checks import validate
from .ingest import ingest, dataset
from .preflight import preflight


def register(commands):
    sub = commands.add_parser(
        "portable", help="Import, preflight and compare stored development studies"
    ).add_subparsers(dest="action", required=True)
    for name, fields in {
        "import": "recipe directory",
        "inspect": "directory",
        "preflight": "directory",
        "promote": "registry run directory policy",
        "rollback": "registry",
        "predict": "registry geometry",
        "adapters": "",
        "evaluate": "directory policy",
    }.items():
        p = sub.add_parser(name)
        for field in fields.split():
            p.add_argument(field, type=Path)
        if name == "preflight":
            p.add_argument("--engines", type=Path)
            p.add_argument("--smoke")
            p.add_argument("--output", type=Path)
            p.add_argument("--gpu", type=int, default=0, choices=(0, 1))
        if name == "predict":
            p.add_argument("--require-interval", action="store_true")


def dispatch(args):
    match args.action:
        case "import":
            return ingest(args.recipe, args.directory)
        case "inspect":
            return dataset(args.directory)
        case "preflight":
            return preflight(
                args.directory,
                args.engines,
                smoke=args.smoke,
                output=args.output,
                gpu=args.gpu,
            )
        case "promote":
            return registry.promote(
                args.registry, args.run, args.directory, read(args.policy)
            )
        case "rollback":
            return registry.rollback(args.registry)
        case "predict":
            frames = read_atoms(args.geometry, index=":")
            if len(frames) != 1:
                raise ValueError("Supply one geometry")
            return registry.predict(
                args.registry, frames[0], require_interval=args.require_interval
            )
        case "adapters":
            return adapters.catalog()
        case "evaluate":
            if not dataset(args.directory)["ready"]:
                raise ValueError("Resolve dataset issues before adapter evaluation")
            spec = read(args.policy)
            pool = read_atoms(args.directory / "pool.extxyz", index=":")
            valid = read_atoms(args.directory / "valid.extxyz", index=":")
            calc, identity = adapters.calculator(
                spec["kind"], spec["adapter"], pool, spec.get("options")
            )
            return dict(adapter=identity, metrics=validate(calc, valid, spec["checks"]))
