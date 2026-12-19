# Troubleshooting and frequently asked questions

## Why is the command missing?

Activate the environment used for installation. Run `python -m pip show compact-mlff`, `python -m pip check` and `command -v compact-mlff`. If the script is outside the environment, run `python -m compact_mlff.cli --version` to check the interpreter. Install from the repository root with Python 3.11 or later on Linux.

## Can I work offline?

After installation the CPU demo and materials examples work offline. The pinned wheel list under docs/v1 applies to CPython 3.11 on Linux x86_64. Use the standard install on other supported Python versions. If a notebook cannot import the package, check `sys.executable` in its kernel and launch Jupyter from the activated environment.

## Why did the study return NO_MATCH?

Inspect the stop reason, coverage, worst error ratio and rejected profile checks in report.json. A ratio above one exceeds a limit. A passing error ratio can still fail a coverage or model resource gate. No model is exported in that case. Review the development data and physics before starting a new study. Keep independent checks sealed.

## Why did a stored dataset fail to load?

Each ExtXYZ frame needs total energy in eV, Cartesian forces in eV/Å, a matching method ID, a role and a source group. Inspect one frame with ASE. Check for duplicated structures, shared pool and validation groups, inconsistent charge or spin and mixed boundary conditions. Use separate original trajectories for separate roles. Never rename a holdout to get past the checks.

## Can I resume after interruption?

Run `compact-mlff study status result` and repeat the original run command with `--resume` only for an interrupted study with the original contract. A completed directory is immutable. Changed data, software or plugin fingerprints require a new directory. For a GPU worker, use the corresponding submit command with the original physical GPU and check its service log first.

## What if verification fails?

Restore the complete original directory from a trusted copy. Do not regenerate checksums to silence the error. A standalone model needs the whole model directory. Use study verify on the parent study and the Python open_model context manager for the bundle.

## Can I run the wheel on a GPU?

The base wheel supplies adapters. Install and check the separate [engine prerequisites](GPU.md). Use the source tree and set COMPACT_MLFF_ROOT for local profiles. A stock CPU xTB executable cannot satisfy GPU evidence checks. Use the CPU demo if the external programs are unavailable.

## What should I include in a bug report?

Include the package version, Python version, OS, smallest synthetic reproduction and sanitized error. Remove usernames, credentials, host paths and private data. A failed scientific check is worth reporting with its method, units and thresholds.
