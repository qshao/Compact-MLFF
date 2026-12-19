# Contributing to Compact-MLFF

Begin with a small reproducible study. A scoring rule can live in its own distribution using the [plugin API](docs/v1/PLUGINS.md). For engine or estimator changes, review the [architecture](docs/v1/ARCHITECTURE.md) and add tests for contract changes, units, errors and recovery.

## Development loop

In a fresh Python 3.11 environment from the portable source root, run the following.

```bash
python -m pip install -e '.[test]' build
python -m pytest -q tests/test_*.py
python -m build
```

Validate the wheel in a new environment outside the source tree. Follow the CPU tutorial, install the example plugin and run its example. CI runs these checks on Linux. For a pinned Python 3.11 environment see the tutorial. The research workspace has additional integration tests requiring separately provisioned dependencies.

## Review checklist

1. Describe the scientific assumption, affected commands, previous behavior and acceptance test. Include a small failing example for a fix.
2. Keep new dependencies optional when possible. Document provenance, licenses and runtime needs. Do not submit machine paths, private logs, third-party binaries, weights or real datasets without review.
3. Use deterministic fixtures. Separate development groups and keep final holdouts out of training, offsets, selection, stopping and tuning. Record failed limits. Test units, unsupported chemistry, exhausted budgets and interrupted jobs.
4. Update examples and documentation with behavior changes. Preserve old evidence. Use a new API group for incompatible plugin changes.
5. Include test commands and observed results in the proposed change. Distinguish local tests from hardware and scientific validation. Report sensitive issues privately to maintainers before sharing reproducing data.

For a pull request, branch from main, keep each change focused and include the smallest useful regression test. For a bug report include the software version, operating system, reproduction steps and observed output. Remove credentials, user paths and private data from all reports. Use the [Python API](docs/v1/API.md) for external integrations. Compatibility for internal implementation modules is limited.

## Add a reader, calculator, trainer or application check

Start from the [adapter package](examples/adapters/pyproject.toml) and follow the [callable contracts](docs/v1/PORTABLE.md#contribute-an-adapter). Include a small CPU fixture, explicit units, a physical invariance check and a failure case. Keep validation labels out of trainer callbacks. Use the [ranking API](docs/v1/PLUGINS.md) for changes that only score existing candidates.
