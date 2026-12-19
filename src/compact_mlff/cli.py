"""Command-line entry point for the supported platform workflows."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .config import load_config
from .environment import doctor


def build_parser():
    parser = argparse.ArgumentParser(prog='compact-mlff')
    from importlib.metadata import PackageNotFoundError, version
    try:
        installed = version("compact-mlff")
    except PackageNotFoundError:
        installed = "source checkout"
    parser.add_argument("--version", action="version", version=f"compact-mlff {installed}")
    commands = parser.add_subparsers(dest='command', required=True)
    project = commands.add_parser("run", help="Execute a development project")
    project.add_argument("config",type=Path)
    project.add_argument("--resume",action="store_true")
    project.add_argument("--preflight",action="store_true")
    from .study.cli import register
    register(commands)
    from .portable.cli import register as portable_register
    portable_register(commands)
    commands.add_parser('doctor', help='Inspect environment and test CUDA availability')

    coverage = commands.add_parser('coverage', help='Verify and summarize an iterative development run')
    coverage.add_argument('directory')

    data = commands.add_parser('data').add_subparsers(dest='operation', required=True)
    for operation in ('validate', 'split'):
        data.add_parser(operation).add_argument('config')

    train = commands.add_parser('train')
    train.add_argument('config')
    train.add_argument('--backend', required=True, choices=['mace', 'nep'])
    train.add_argument('--run-dir')

    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('config')
    evaluate.add_argument('--artifact', required=True)
    evaluate.add_argument('--output', required=True)
    evaluate.add_argument('--final', action='store_true')
    evaluate.add_argument('--selection', help='Required immutable selection JSON for final holdout')

    select = commands.add_parser('select', help='Seal model identity before final holdout access')
    select.add_argument('config')
    select.add_argument('--artifact', required=True)
    select.add_argument('--output', required=True)

    for operation, help_text in (
        ('md-test', 'Run real GPU validation MD'),
        ('benchmark', 'Measure warmed-up calculator and repeated GPU MD timing'),
    ):
        command = commands.add_parser(operation, help=help_text)
        command.add_argument('config')
        command.add_argument('--artifact', required=True)
        command.add_argument('--output', required=True)
        command.add_argument('--backend', choices=['mace', 'nep', 'qnep'],
                             help='Optional assertion of the saved artifact family')

    package = commands.add_parser('package', help='Create a local evidence bundle with audited research gates')
    package.add_argument('config')
    package.add_argument('--evidence', required=True)
    package.add_argument('--output', required=True)
    package.add_argument('--backend', choices=['mace', 'nep', 'qnep'],
                         help='Optional single-family research artifact; cannot earn full G1 alone')
    return parser


def run_data(args, config):
    raw_directory = config['reference_data']['raw_directory']
    if args.operation == 'split':
        from .data.pipeline import prepare_water

        split = config['data_split']
        prepare_water(raw_directory, split['output'], split['seed'])
        return None

    from .data.provenance import inspect_water

    records, metadata = inspect_water(raw_directory)
    for record in records:
        record.validate()
    return {'status': 'PASS', 'count': len(records), 'provenance': metadata}


def training_config(config, backend):
    model = {**config['models'][backend], 'manifest': config['reference_data']['manifest'],
             'seed': config['data_split']['seed']}
    long_range = config.get('long_range', {})
    if long_range.get('enabled'):
        if long_range['candidate'] == 'mace_les':
            if backend != 'mace':
                raise ValueError('MACELES requires the MACE adapter')
            model.update(architecture='MACELES', les_arguments=long_range['les_arguments'])
        else:
            if backend != 'nep':
                raise ValueError('Native qNEP requires the NEP adapter')
            model['long_range'] = True
    return model


def run_training(args, config):
    from .backends.mace import MACEBackend
    from .backends.nep import NEPBackend

    model = training_config(config, args.backend)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    directory = Path(args.run_dir or f'runs/{config["mode"]}_{args.backend}_{stamp}')
    backend = MACEBackend() if args.backend == 'mace' else NEPBackend()
    artifact = backend.train(model, directory)
    return {'status': 'PASS', 'backend': artifact.backend, 'model': str(artifact.model_path),
            'artifact': str(artifact.run_dir / 'artifact.json')}


def run_dynamics(args, config):
    from .workflow.runner import load_artifact
    from .workflow.validation import benchmark_artifact, run_md_artifact

    if args.backend and load_artifact(args.artifact).backend != args.backend:
        raise ValueError('Requested backend differs from saved artifact')
    operation = run_md_artifact if args.command == 'md-test' else benchmark_artifact
    return operation(args.artifact, config, args.output)


def dispatch(args):
    if args.command == 'doctor':
        return doctor()

    if args.command == 'coverage':
        from .optimization.campaign_report import report
        return report(args.directory)

    config = load_config(args.config)
    if args.command == 'data':
        return run_data(args, config)
    if args.command == 'train':
        return run_training(args, config)
    if args.command in {'md-test', 'benchmark'}:
        return run_dynamics(args, config)
    if args.command == 'package':
        from .workflow.package import package_release

        return package_release(args.evidence, args.output, args.backend)
    if args.command == 'select':
        from .workflow.runner import seal_selection

        return seal_selection(args.artifact, args.output)

    from .workflow.runner import evaluate_artifact

    return evaluate_artifact(args.artifact, args.output, role='test' if args.final else 'valid',
                             final=args.final, selection_path=args.selection)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command in ('study', 'portable','run'):
        from .study.cli import dispatch as study
        from subprocess import SubprocessError
        try:
            if args.command=="run":
                from .portfolio.workflow import recipe,preflight,run
                from .study.cli import submit
                p=recipe(args.config)
                if args.preflight:
                    result=preflight(args.config)
                elif "gpu" in p:
                    args.action="project"
                    args.gpu=p["gpu"]
                    args.output=Path(p["output"])
                    result=submit(args)
                else:
                    result=run(args.config,args.resume)
            elif args.command == 'portable':
                from .portable.cli import dispatch as portable
                result = portable(args)
            else:
                result = study(args)
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, SubprocessError, ImportError) as exc:
            parser.error(str(exc))
    else:
        result = dispatch(args)
    if result is not None:
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
